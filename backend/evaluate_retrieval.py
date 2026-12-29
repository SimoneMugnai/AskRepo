"""Compare retrieval methods on pinned repository snapshots."""

import argparse
import json
import sqlite3
from math import ceil
from pathlib import Path
from time import perf_counter

from backend.embeddings import (
    DEFAULT_EMBEDDING_URL,
    DEFAULT_MODEL,
    EmbeddingError,
    LocalEmbedder,
)
from backend.retrieval import RRF_K, SEARCH_MODES, SearchIndex, load_snapshot_sources


def evaluate_retrieval(
    snapshot: Path, fixture_path: Path, embedder: LocalEmbedder, *, limit: int = 10
) -> dict:
    """Score file evidence using the same chunks, questions, and cutoff."""
    if limit < 1:
        raise ValueError("The result limit must be positive.")
    sources = load_snapshot_sources(snapshot)
    if not sources:
        raise ValueError("The snapshot has no source records to evaluate.")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    portfolio = "snapshots" in fixture
    if portfolio:
        declared = {
            entry["repository"]: entry["commit_sha"] for entry in fixture["snapshots"]
        }
        if len(declared) != len(fixture["snapshots"]):
            raise ValueError("Each repository must have one declared fixture revision.")
    else:
        declared = {fixture["repository"]: fixture["commit"]}
    indexed = {f"{source.owner}/{source.repository}": source.commit_sha for source in sources}
    if declared != indexed:
        raise ValueError("The fixture repository and commit mappings must match the indexed snapshot.")

    questions = fixture["questions"]
    answerable = [question for question in questions if question["decision"] == "answer"]
    abstentions = [question["id"] for question in questions if question["decision"] == "abstain"]
    score = {mode: 0 for mode in SEARCH_MODES}
    cross_file = {mode: 0 for mode in SEARCH_MODES}
    query_ms = {mode: [] for mode in SEARCH_MODES}
    details = []
    started = perf_counter()
    with SearchIndex(sources, embedder=embedder) as index:
        index_seconds = perf_counter() - started
        summary = index.summary
        for question in questions:
            expected = (
                [f"{source['repository']}:{source['path']}" for source in question["sources"]]
                if portfolio
                else question["sources"]
            )
            repositories = question.get("repositories")
            scored = question["decision"] == "answer"
            needs_all = question["category"] == "cross-file"
            row = {
                "id": question["id"],
                "question": question["question"],
                "category": question["category"],
                "decision": question["decision"],
                "modes": {},
            }
            if repositories is not None:
                row["repositories"] = repositories
            for mode in SEARCH_MODES:
                started = perf_counter()
                matches = index.search(
                    question["question"], mode=mode, limit=limit, repositories=repositories
                )
                query_ms[mode].append((perf_counter() - started) * 1000)
                first_ranks = {}
                for rank, chunk in enumerate(matches, start=1):
                    source = chunk.source
                    key = f"{source.owner}/{source.repository}:{source.path}" if portfolio else source.path
                    first_ranks.setdefault(key, rank)
                ranks = {path: first_ranks.get(path) for path in expected}
                present = sum(rank is not None for rank in ranks.values())
                hit = None
                if scored:
                    hit = present == len(expected) if needs_all else present > 0
                if hit:
                    score[mode] += 1
                    cross_file[mode] += needs_all
                row["modes"][mode] = {
                    "hit": hit,
                    "expected_path_ranks": ranks,
                    "ranked_citations": [chunk.source_url for chunk in matches],
                }
            details.append(row)

    report_scope = (
        {"repositories": summary["repositories"]}
        if portfolio
        else {"repository": fixture["repository"], "commit": fixture["commit"]}
    )
    return {
        **report_scope,
        "cutoff": limit,
        "source_count": summary["source_count"],
        "chunk_count": summary["chunk_count"],
        "rrf_k": RRF_K,
        "answerable_count": len(answerable),
        "cross_file_count": sum(question["category"] == "cross-file" for question in answerable),
        "unscored_abstentions": abstentions,
        "index_seconds": round(index_seconds, 3),
        "modes": {
            mode: {
                "hits": score[mode],
                "cross_file_hits": cross_file[mode],
                "warm_query_p95_ms": (
                    round(sorted(query_ms[mode])[ceil(0.95 * len(query_ms[mode])) - 1], 2)
                    if query_ms[mode]
                    else None
                ),
            }
            for mode in SEARCH_MODES
        },
        "questions": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--fixture", type=Path, default=Path("data/evaluation/askrepo.json"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embedding-url", default=DEFAULT_EMBEDDING_URL)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        with LocalEmbedder(model=args.model, base_url=args.embedding_url) as embedder:
            result = evaluate_retrieval(args.snapshot, args.fixture, embedder, limit=args.limit)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, EmbeddingError) as error:
        parser.exit(1, f"error: {error}\n")
    result["model"] = args.model
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
