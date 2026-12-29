"""Check chat decisions and cited sources on a pinned fixture. Review facts manually."""

import argparse
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from backend import chat
from backend.answers import AnswerError
from backend.embeddings import EmbeddingError
from backend.retrieval import SEARCH_MODES


def _expected_sources(item: dict, repositories: list[str]) -> list[dict]:
    sources = item["sources"]
    if not isinstance(sources, list) or bool(sources) != (item["decision"] == "answer"):
        raise ValueError("Answerable questions need sources and abstentions must have none.")
    resolved = []
    for source in sources:
        if isinstance(source, str):
            if len(repositories) != 1:
                raise ValueError("Specify a repository for each multi-repository source.")
            source = {"repository": repositories[0], "path": source}
        path = source["path"]
        if source["repository"] not in repositories or not isinstance(path, str) or not path.strip():
            raise ValueError("Expected sources must have a path and belong to the question scope.")
        resolved.append(source)
    return resolved


def _questions(fixture: dict, revisions: dict[str, str]) -> list[dict]:
    """Validate all scopes and resolve legacy paths before the first model call."""
    snapshots = fixture.get("snapshots")
    if snapshots is None:
        snapshots = [{"repository": fixture["repository"], "commit_sha": fixture["commit"]}]
    pinned = {entry["repository"]: entry["commit_sha"] for entry in snapshots}
    if not pinned or len(pinned) != len(snapshots) or pinned != revisions:
        raise ValueError("The fixture repositories and commits must match the saved index.")

    questions = fixture["questions"]
    if not isinstance(questions, list) or not questions:
        raise ValueError("The fixture needs at least one question.")
    rows = []
    seen = set()
    for item in questions:
        if not isinstance(item, dict) or item.get("decision") not in ("answer", "abstain"):
            raise ValueError("Each question needs an answer or abstain decision.")
        if not isinstance(item.get("id"), str) or not item["id"].strip() or item["id"] in seen:
            raise ValueError("Question IDs must be unique nonempty strings.")
        seen.add(item["id"])
        question = item.get("question")
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError("Each question needs 1 to 2000 characters.")
        facts = item["facts"]
        if not isinstance(facts, list) or not facts or not all(
            isinstance(fact, str) and fact.strip() for fact in facts
        ):
            raise ValueError("Each question needs expected facts for review.")
        scope = item.get("repositories", list(pinned))
        if not isinstance(scope, list) or not scope or not set(scope) <= pinned.keys():
            raise ValueError("Question repositories must belong to the fixture.")
        rows.append({**item, "sources": _expected_sources(item, scope)})
    return rows


MODEL_FAILURE = "The model request failed during answer evaluation."


def _write_checkpoint(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            json.dump(report, file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def evaluate_answers(
    settings: chat.ChatSettings, fixture_path: Path, *, output: Path | None = None
) -> dict:
    """Run independent questions through the same retrieval and generation path as chat."""
    if output is not None and output.resolve() in {fixture_path.resolve(), settings.index_path.resolve()}:
        raise ValueError("--output must differ from --fixture and --index.")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
    if not isinstance(fixture, dict):
        raise ValueError("Expected a JSON fixture object.")
    snapshots = chat.index_summary(settings)["repositories"]
    revisions = {entry["repository"]: entry["commit_sha"] for entry in snapshots}
    try:
        questions = _questions(fixture, revisions)
    except (TypeError, KeyError):
        raise ValueError("The fixture contains missing or invalid fields.") from None

    rows = []
    if output is not None:
        _write_checkpoint(output, _report(settings, snapshots, rows, len(questions), "running"))
    for item in questions:
        scope = item.get("repositories")
        started = perf_counter()
        try:
            result = chat.answer_question(item["question"], settings=settings, repositories=scope)
        except (AnswerError, EmbeddingError):
            if output is not None:
                report = _report(settings, snapshots, rows, len(questions), "failed")
                _write_checkpoint(output, {**report, "error": MODEL_FAILURE})
            raise
        seconds = perf_counter() - started
        decision = "abstain" if result.abstained else "answer"
        hit = None
        if item["decision"] == "answer":
            expected = {
                (s["repository"], revisions[s["repository"]], s["path"]) for s in item["sources"]
            }
            cited = {(c.repository, c.commit_sha, c.path) for c in result.citations}
            needs_all = item.get("category") == "cross-file"
            hit = not result.abstained and (expected <= cited if needs_all else bool(expected & cited))
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "category": item.get("category"),
            "repositories": scope,
            "expected_decision": item["decision"],
            "expected_facts": item["facts"],
            "expected_sources": item["sources"],
            "actual": asdict(result),
            "seconds": round(seconds, 3),
            "decision_match": decision == item["decision"],
            "expected_source_hit": hit,
            "manual_review": None,
        })
        if output is not None:
            _write_checkpoint(output, _report(settings, snapshots, rows, len(questions), "running"))
            print(f"{item['id']} {decision} {seconds:.3f}s", file=sys.stderr, flush=True)

    report = _report(settings, snapshots, rows, len(questions), "complete" if output else None)
    if output is not None:
        _write_checkpoint(output, report)
    return report


def _report(settings: chat.ChatSettings, snapshots: list[dict], rows: list[dict],
            question_count: int, status: str | None) -> dict:
    report = {
        "chat_model": settings.chat_model,
        "mode": settings.mode,
        "embedding_model": settings.embedding_model if settings.mode != "bm25" else None,
        "snapshots": snapshots,
        "summary": {
            "question_count": len(rows),
            "decision_matches": sum(row["decision_match"] for row in rows),
            "answerable_count": sum(row["expected_decision"] == "answer" for row in rows),
            "expected_source_hits": sum(row["expected_source_hit"] is True for row in rows),
        },
        "review_note": (
            "Source hits require every expected file for cross-file questions and any expected "
            "file for other answerable questions. Review factual correctness manually."
        ),
        "questions": rows,
    }
    if status is not None:
        report.update(status=status, completed_count=len(rows), question_count=question_count)
    return report


def main() -> None:
    defaults = chat.ChatSettings.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path("data/evaluation/askrepo.json"))
    parser.add_argument("--index", type=Path, default=defaults.index_path)
    parser.add_argument("--mode", choices=SEARCH_MODES, default=defaults.mode)
    parser.add_argument("--chat-model", default=defaults.chat_model)
    parser.add_argument("--chat-url", default=defaults.chat_url)
    parser.add_argument("--embedding-model", default=defaults.embedding_model)
    parser.add_argument("--embedding-url", default=defaults.embedding_url)
    parser.add_argument("--output", type=Path, help="Save a report checkpoint after each answer")
    args = parser.parse_args()
    settings = chat.ChatSettings(
        index_path=args.index, mode=args.mode,
        chat_model=args.chat_model, chat_url=args.chat_url,
        embedding_model=args.embedding_model, embedding_url=args.embedding_url,
    )
    try:
        report = evaluate_answers(settings, args.fixture, output=args.output)
    except (AnswerError, EmbeddingError):
        parser.exit(1, f"error: {MODEL_FAILURE}\n")
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
