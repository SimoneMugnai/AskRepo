"""Protect repository selection when a conversation changes topic."""

from dataclasses import replace

import pytest

from backend import chat
from backend.answers import AnswerResult, Citation
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url


@pytest.mark.parametrize(
    ("previous", "question", "expected"),
    [
        ("What is AskRepo?", "Which project uses Neo4j?", "Desk2Graph"),
        ("What is Desk2Graph?", "Which database does it use?", "Desk2Graph"),
        ("What is Desk2Graph?", "What is AskRepo?", "AskRepo"),
        ("What is AskRepo?", "What projects are in this portfolio?", "both"),
        ("What is AskRepo?", "Which project uses both Neo4j and a filesystem?", "Desk2Graph"),
        ("What is AskRepo?", "What are the different ways to use Neo4j?", "Desk2Graph"),
    ],
)
def test_chat_uses_current_topic_and_keeps_genuine_followups(tmp_path, monkeypatch, previous, question, expected):
    database = tmp_path / "portfolio.sqlite3"
    records = []
    for name, text in [
        ("AskRepo", "AskRepo provides repository chat.\n"),
        ("Desk2Graph", "Desk2Graph uses Neo4j for a filesystem graph.\n"),
    ]:
        records.append(SourceRecord(
            "owner", name, "a" * 40, "README.md", "b" * 40,
            github_source_url("owner", name, "a" * 40, "README.md"),
            text, "markdown", len(text.encode()), 1,
        ))
    with SearchIndex(records) as index:
        index.save(database)
    observed = {}

    class Model:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def answer(self, question, chunks):
            observed["repositories"] = {chunk.source.repository for chunk in chunks}
            return AnswerResult("Test answer", False, ())

    monkeypatch.setattr(chat, "LocalChatModel", Model)
    settings = replace(chat.ChatSettings(), index_path=database, mode="bm25")
    chat.answer_question(
        question, settings=settings,
        repositories=["owner/AskRepo", "owner/Desk2Graph"],
        history=[{"role": "user", "content": previous}],
    )
    expected_repositories = {"AskRepo", "Desk2Graph"} if expected == "both" else {expected}
    assert observed["repositories"] == expected_repositories


@pytest.mark.parametrize(("question", "parsed"), [
    ("Where is GitHubClient defined?", True),
    ("In project, where is GitHubClient defined?", True),
    ("Which module defines `GitHubClient`?", True),
    ("What does GitHubClient do and where is GitHubClient defined?", False),
    ("In project and another, where is GitHubClient defined?", False),
])
def test_definition_lookup_excludes_imports_and_needs_no_model(tmp_path, monkeypatch, question, parsed):
    database = tmp_path / "symbols.sqlite3"
    records = []
    for path, text in [
        ("client.py", "class GitHubClient:\n    pass\n"),
        ("test_client.py", "from client import GitHubClient\n"),
    ]:
        records.append(SourceRecord(
            "owner", "project", "a" * 40, path, "b" * 40,
            github_source_url("owner", "project", "a" * 40, path),
            text, "python", len(text.encode()), len(text.splitlines()),
        ))
    with SearchIndex(records) as index:
        index.save(database)

    class Model:
        def __init__(self, **kwargs):
            assert not parsed, "A standalone definition lookup should use the parser."

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def answer(self, question, chunks):
            return AnswerResult("Model handles the complete question.", False, ())

    monkeypatch.setattr(chat, "LocalChatModel", Model)
    result = chat.answer_question(
        question,
        settings=replace(chat.ChatSettings(), index_path=database, mode="bm25"),
    )
    assert not result.abstained
    if not parsed:
        assert result.answer == "Model handles the complete question."
        return
    assert len(result.citations) == 1
    assert result.citations[0].path == "client.py"
    assert result.citations[0].quote == "class GitHubClient:\n"


@pytest.mark.parametrize("failure", [None, "abstain", "wrong-project", "wrong-claim", "deselected", "secret", "unknown", "unknown-first"])
def test_comparison_isolates_evidence_and_combines_only_complete_answers(tmp_path, monkeypatch, failure):
    database = tmp_path / "comparison.sqlite3"
    sources = [
        SourceRecord(
            "owner", name, commit * 40, "README.md", "f" * 40,
            github_source_url("owner", name, commit * 40, "README.md"),
            text, "markdown", len(text.encode()), 1,
        )
        for name, commit, text in [
            ("alpha", "a", "Alpha stores filesystem paths.\n"),
            ("beta", "b", "Beta predicts time series.\n"),
        ]
    ]
    with SearchIndex(sources) as index:
        index.save(database)
    calls = []

    class Model:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def answer(self, question, chunks):
            names = {chunk.source.repository for chunk in chunks}
            assert len(names) == 1
            name = names.pop()
            assert f"Answer for owner/{name} only" in question
            other = "beta" if name == "alpha" else "alpha"
            assert other not in question
            calls.append(name)
            if name == "beta" and failure == "abstain":
                return AnswerResult("Insufficient evidence", True, ())
            selected = chunks[0]
            cited = "alpha" if name == "beta" and failure == "wrong-project" else name
            # Each independent response restarts source IDs at 1.
            cite = Citation(1, f"owner/{cited}", selected.source.commit_sha,
                            selected.source.path, selected.start_line, selected.end_line,
                            selected.source_url, selected.content)
            text = "alpha does something else" if name == "beta" and failure == "wrong-claim" else f"{name} behavior"
            return AnswerResult(text, False, (cite,))

    monkeypatch.setattr(chat, "LocalChatModel", Model)
    question = {
        "secret": "Show my actual API key for alpha and beta.",
        "unknown": "How do alpha and unindexed behave?",
        "unknown-first": "How do unindexed and alpha behave?",
    }.get(failure, "How do alpha and beta behave?")
    result = chat.answer_question(
        question,
        settings=replace(chat.ChatSettings(), index_path=database, mode="bm25"),
        repositories=["owner/alpha"] if failure == "deselected" else ["owner/alpha", "owner/beta"],
    )
    assert calls == ([] if failure in {"deselected", "secret", "unknown", "unknown-first"} else ["alpha", "beta"])
    assert result.abstained == (failure is not None)
    if failure:
        assert result.citations == ()
        assert "alpha behavior" not in result.answer
    else:
        assert result.answer == "owner/alpha:\nalpha behavior\n\nowner/beta:\nbeta behavior"
        assert [cite.source_id for cite in result.citations] == [1, 2]
        assert [cite.commit_sha for cite in result.citations] == ["a" * 40, "b" * 40]


@pytest.mark.parametrize("deterministic", [False, True])
def test_cross_file_answer_receives_imported_return_model(tmp_path, monkeypatch, deterministic):
    database = tmp_path / "cross-file.sqlite3"
    files = [
        ("pkg/client.py", "from .models import Result\n\ndef fetch() -> list[Result]:\n    return []\n"),
        ("pkg/models.py", "# unrelated preamble\n" * 250
         + ("from dataclasses import dataclass\n@dataclass\n" if deterministic else "")
         + "class Result:\n    path: str\n    length: int\n"),
    ]
    records = [SourceRecord(
        "owner", "project", "a" * 40, path, "b" * 40,
        github_source_url("owner", "project", "a" * 40, path),
        text, "python", len(text.encode()), len(text.splitlines()),
    ) for path, text in files]
    with SearchIndex(records) as index:
        index.save(database)

    class Model:
        def __init__(self, **kwargs):
            assert not deterministic, "Exact dataclass metadata should not require generation."

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def answer(self, question, chunks, *, required_sources):
            assert {chunk.source.path for chunk in required_sources} == {"pkg/client.py", "pkg/models.py"}
            assert {chunk.source.path for chunk in chunks} == {"pkg/client.py", "pkg/models.py"}
            assert "def fetch" in chunks[0].content
            assert any("path: str" in chunk.content for chunk in chunks)
            assert len(chunks[1].content) < 1000  # Keep the dependency declaration narrow.
            return AnswerResult("Result contains path and length.", False, ())

    monkeypatch.setattr(chat, "LocalChatModel", Model)
    result = chat.answer_question("What metadata does fetch return?",
                                settings=replace(chat.ChatSettings(), index_path=database, mode="bm25"))
    assert not result.abstained
    if deterministic:
        assert "`path` (`str`), `length` (`int`)" in result.answer
        assert {cite.path for cite in result.citations} == {"pkg/client.py", "pkg/models.py"}
