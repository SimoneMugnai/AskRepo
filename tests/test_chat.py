"""Protect repository selection when a conversation changes topic."""

from dataclasses import replace

import pytest

from backend import chat
from backend.answers import AnswerResult
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url


@pytest.mark.parametrize(
    ("previous", "question", "expected"),
    [
        ("What is AskRepo?", "Which project uses Neo4j?", "Desk2Graph"),
        ("What is Desk2Graph?", "Which database does it use?", "Desk2Graph"),
        ("What is Desk2Graph?", "What is AskRepo?", "AskRepo"),
        ("What is AskRepo?", "What projects are in this portfolio?", "both"),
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
