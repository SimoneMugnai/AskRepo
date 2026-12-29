"""Verify answer evaluation against stubbed chat responses without model services."""

import json
from pathlib import Path

import pytest

from backend import chat, evaluate_answers
from backend.answers import AnswerError, AnswerResult, Citation
from backend.sources import github_source_url

FIRST = {"repository": "org/first", "commit_sha": "a" * 40}
SECOND = {"repository": "org/second", "commit_sha": "b" * 40}
SOURCES = [{"repository": item["repository"], "path": "main.py"} for item in (FIRST, SECOND)]


@pytest.mark.parametrize("name", ["portfolio.json", "portfolio-generalization.json"])
def test_bundled_portfolio_fixture_loads_without_external_services(monkeypatch, name):
    fixture_path = Path(__file__).resolve().parents[1] / "data/evaluation" / name
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(chat, "index_summary", lambda _: {"repositories": fixture["snapshots"]})
    called = []

    def answer(question, **kwargs):
        called.append(question)
        return AnswerResult("No model needed for fixture validation.", True, ())

    monkeypatch.setattr(chat, "answer_question", answer)
    report = evaluate_answers.evaluate_answers(chat.ChatSettings(), fixture_path)
    assert called == [item["question"] for item in fixture["questions"]]
    assert report["summary"]["question_count"] == len(called)
    assert report["snapshots"] == fixture["snapshots"]


def _fixture(tmp_path, **fields):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fields), encoding="utf-8")
    return path


def _question(name, sources, **fields):
    return {
        "id": name, "question": f"Question {name}?", "facts": [f"Review {name}."],
        "decision": "answer" if sources else "abstain", "sources": sources, **fields,
    }


def _answer(*snapshots):
    citations = []
    for i, snapshot in enumerate(snapshots, 1):
        repository, commit = snapshot["repository"], snapshot["commit_sha"]
        url = github_source_url(*repository.split("/"), commit, "main.py")
        citations.append(Citation(i, repository, commit, "main.py", 1, 1, url + "#L1", "text"))
    return AnswerResult("Needs review.", not citations, tuple(citations))


def test_portfolio_evaluation_tracks_repositories_revisions_and_decisions(tmp_path, monkeypatch):
    questions = [
        _question("both", SOURCES, category="cross-file"),
        _question("partial", SOURCES, category="cross-file"),
        _question("any", SOURCES),
        _question("different project", SOURCES[1:]),
        _question("wrong revision", SOURCES[1:]),
        _question("scoped", SOURCES[1:], repositories=["org/second"]),
        _question("missed", SOURCES),
        _question("unknown", []),
    ]
    fixture = _fixture(tmp_path, snapshots=[SECOND, FIRST], questions=questions)
    responses = iter([
        _answer(FIRST, SECOND), _answer(FIRST), _answer(FIRST), _answer(FIRST),
        _answer({**SECOND, "commit_sha": "c" * 40}), _answer(SECOND), _answer(), _answer(),
    ])
    settings = chat.ChatSettings(mode="hybrid")
    calls = []

    def answer(question, *, settings, repositories):
        calls.append((question, settings, repositories))
        return next(responses)

    monkeypatch.setattr(chat, "index_summary", lambda _: {"repositories": [FIRST, SECOND]})
    monkeypatch.setattr(chat, "answer_question", answer)
    report = evaluate_answers.evaluate_answers(settings, fixture)
    assert calls == [(q["question"], settings, q.get("repositories")) for q in questions]
    assert report["snapshots"] == [FIRST, SECOND]
    assert report["mode"] == settings.mode
    assert report["embedding_model"] == settings.embedding_model
    assert report["summary"] == {
        "question_count": 8, "answerable_count": 7, "decision_matches": 7, "expected_source_hits": 3,
    }
    rows = report["questions"]
    assert [row["expected_source_hit"] for row in rows] == [
        True, False, True, False, False, True, False, None,
    ]
    assert all(row["manual_review"] is None and row["seconds"] >= 0 for row in rows)
    assert rows[0]["expected_facts"] == questions[0]["facts"]
    assert rows[0]["actual"]["citations"][1]["repository"] == "org/second"
    assert rows[6]["actual"]["abstained"] and not rows[6]["decision_match"]


@pytest.mark.parametrize(
    "change",
    [
        {"snapshots": [FIRST, {**SECOND, "commit_sha": "c" * 40}]},
        {"snapshots": [FIRST]},
        {"snapshots": [FIRST, SECOND, SECOND]},
        {"questions": [_question("ok", SOURCES), _question("unknown", [], repositories=["org/no"])]},
        {"questions": [_question("ambiguous", ["main.py"])]},
        {"questions": [_question("outside", SOURCES, repositories=["org/first"])]},
    ],
)
def test_fixture_must_match_before_any_generation(tmp_path, monkeypatch, change):
    fields = {"snapshots": [FIRST, SECOND], "questions": [_question("q", SOURCES)]}
    fixture = _fixture(tmp_path, **(fields | change))
    monkeypatch.setattr(chat, "index_summary", lambda _: {"repositories": [FIRST, SECOND]})
    monkeypatch.setattr(chat, "answer_question", lambda *args, **kwargs: pytest.fail())
    with pytest.raises(ValueError):
        evaluate_answers.evaluate_answers(chat.ChatSettings(), fixture)


def test_cli_runs_original_fixture_format_and_passes_settings(tmp_path, monkeypatch, capsys):
    fixture = _fixture(
        tmp_path, repository=FIRST["repository"], commit=FIRST["commit_sha"],
        questions=[_question("q", ["main.py"])],
    )
    settings = chat.ChatSettings(
        index_path=Path("test.sqlite3"), mode="bm25", chat_model="local",
        chat_url="http://127.0.0.1:8081", embedding_url="http://127.0.0.1:8080",
        embedding_model="test-embedder",
    )
    monkeypatch.setattr("sys.argv", [
        "evaluate_answers", "--index", str(settings.index_path), "--fixture", str(fixture),
        "--mode", settings.mode, "--chat-model", settings.chat_model, "--chat-url", settings.chat_url,
        "--embedding-url", settings.embedding_url, "--embedding-model", settings.embedding_model,
    ])
    monkeypatch.setattr(chat, "index_summary", lambda _: {"repositories": [FIRST]})

    def answer(question, **kwargs):
        assert kwargs == {"settings": settings, "repositories": None}
        return _answer(FIRST)

    monkeypatch.setattr(chat, "answer_question", answer)
    evaluate_answers.main()
    report = json.loads(capsys.readouterr().out)
    assert report["chat_model"] == "local" and report["embedding_model"] is None
    assert report["questions"][0]["expected_sources"] == SOURCES[:1]
    assert report["summary"]["expected_source_hits"] == 1


@pytest.mark.parametrize("target", ["fixture", "index"])
@pytest.mark.parametrize("alias", ["direct", "relative", "symlink"])
def test_checkpoint_cannot_replace_inputs(tmp_path, monkeypatch, target, alias):
    fixture = _fixture(tmp_path, snapshots=[FIRST], questions=[_question("q", SOURCES[:1])])
    index = tmp_path / "index.sqlite3"
    index.write_bytes(b"saved index")
    original = (fixture.read_bytes(), index.read_bytes())
    output = fixture if target == "fixture" else index
    if alias == "relative":
        output = tmp_path / "reports" / ".." / output.name
    elif alias == "symlink":
        link = tmp_path / "report.json"
        try:
            link.symlink_to(output)
        except OSError:
            pytest.skip("This system does not allow symlinks.")
        output = link

    monkeypatch.setattr(chat, "index_summary", lambda _: pytest.fail("Opened index before validation"))
    with pytest.raises(ValueError, match="--output must differ"):
        evaluate_answers.evaluate_answers(chat.ChatSettings(index_path=index), fixture, output=output)
    assert (fixture.read_bytes(), index.read_bytes()) == original
    assert not (tmp_path / "reports").exists()
    if alias == "symlink":
        assert output.is_symlink()


def test_failed_model_call_preserves_completed_checkpoint(tmp_path, monkeypatch, capsys):
    fixture = _fixture(
        tmp_path, snapshots=[FIRST],
        questions=[_question("first", SOURCES[:1]), _question("second", [])],
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(chat, "index_summary", lambda _: {"repositories": [FIRST]})

    def answer(question, **kwargs):
        if question == "Question first?":
            return _answer(FIRST)
        checkpoint = json.loads(output.read_text(encoding="utf-8"))
        assert checkpoint["status"] == "running"
        assert checkpoint["completed_count"] == 1
        raise AnswerError("private provider detail")

    monkeypatch.setattr(chat, "answer_question", answer)
    monkeypatch.setattr("sys.argv", [
        "evaluate_answers", "--fixture", str(fixture), "--output", str(output),
    ])
    with pytest.raises(SystemExit) as failure:
        evaluate_answers.main()

    assert failure.value.code == 1
    saved = output.read_text(encoding="utf-8")
    report = json.loads(saved)
    assert report["status"] == "failed"
    assert report["completed_count"] == 1 and report["question_count"] == 2
    assert [row["id"] for row in report["questions"]] == ["first"]
    assert report["summary"]["expected_source_hits"] == 1
    captured = capsys.readouterr()
    assert "first answer " in captured.err
    assert "private provider detail" not in saved + captured.err
    assert captured.out == ""
