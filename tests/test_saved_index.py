"""Verify that saved search indexes survive reopening and failed replacement."""

import json
import sqlite3
from dataclasses import replace

import pytest

from backend import retrieval
from backend.embeddings import EmbeddingError
from backend.sources import SourceRecord, github_source_url


class CountingEmbedder:
    model = "local-test-model"

    def __init__(self):
        self.document_calls = 0

    def embed_documents(self, documents):
        self.document_calls += 1
        return [
            (0.0, 1.0) if "class GitHubFile" in document else (1.0, 0.0)
            for document in documents
        ]

    def embed_query(self, query):
        return (1.0, 0.0)


def source():
    text = "def list_files():\r\n    return []\r\n"
    return SourceRecord(
        "octocat", "example", "a" * 40, "client.py", "b" * 40,
        github_source_url("octocat", "example", "a" * 40, "client.py"),
        text, "python", len(text.encode()), 2,
    )


def test_saved_search_restores_all_rankings_without_reembedding(tmp_path, monkeypatch, capsys):
    database = tmp_path / "index.sqlite3"
    embedder = CountingEmbedder()
    model_source = replace(
        source(), path="models.py",
        source_url=github_source_url("octocat", "example", "a" * 40, "models.py"),
        content="class GitHubFile:\n    path: str\n", line_count=2,
    )
    with retrieval.SearchIndex([source(), model_source], embedder=embedder) as index:
        expected = {
            mode: index.search("list_files", mode=mode) for mode in retrieval.SEARCH_MODES
        }
        index.save(database)
    assert [chunk.source.path for chunk in expected["dense"]] == ["client.py", "models.py"]
    assert embedder.document_calls == 1

    def forbid_rechunking(*args, **kwargs):
        raise AssertionError("Reopening must use the saved chunks.")

    monkeypatch.setattr(retrieval, "chunk_source", forbid_rechunking)
    with retrieval.SearchIndex.open(database, embedder=embedder) as index:
        assert {
            mode: index.search("list_files", mode=mode) for mode in retrieval.SEARCH_MODES
        } == expected
    assert embedder.document_calls == 1

    monkeypatch.setattr("sys.argv", ["retrieval", str(database), "list_files", "--stored"])
    retrieval.main()
    assert json.loads(capsys.readouterr().out)[0]["source_url"] == source().source_url + "#L1-L2"


def test_failed_replacement_preserves_the_saved_snapshot(tmp_path, monkeypatch):
    database = tmp_path / "index.sqlite3"
    with retrieval.SearchIndex([source()]) as index:
        index.save(database)

    def fail_replace(*args):
        raise OSError("Interrupted save")

    monkeypatch.setattr(retrieval.os, "replace", fail_replace)
    changed = replace(source(), content="changed\n", language="text", line_count=1)
    with retrieval.SearchIndex([changed]) as index:
        with pytest.raises(OSError, match="Interrupted save"):
            index.save(database)
    with retrieval.SearchIndex.open(database) as reopened:
        assert reopened.search("list_files")[0].source == source()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("UPDATE chunks SET vector = '[0, 0]'", "invalid vector"),
        ("UPDATE chunks SET vector = '[1, 0, 0]'", "invalid vector"),
        ("UPDATE code SET rowid = rowid + 5", "keyword index"),
    ],
)
def test_saved_vectors_require_the_same_model_and_valid_index(tmp_path, statement, message):
    database = tmp_path / "index.sqlite3"
    embedder = CountingEmbedder()
    with retrieval.SearchIndex([source()], embedder=embedder) as index:
        index.save(database)
    embedder.model = "different-model"
    with pytest.raises(EmbeddingError, match="model recorded"):
        retrieval.SearchIndex.open(database, embedder=embedder)
    with sqlite3.connect(database) as db:
        db.execute(statement)
    with pytest.raises(ValueError, match=message):
        retrieval.SearchIndex.open(database)


def test_copying_without_an_embedder_preserves_model_metadata(tmp_path):
    database = tmp_path / "index.sqlite3"
    copied = tmp_path / "copied.sqlite3"
    embedder = CountingEmbedder()
    with retrieval.SearchIndex([source()], embedder=embedder) as index:
        index.save(database)
    with retrieval.SearchIndex.open(database) as index:
        index.save(copied)
    with retrieval.SearchIndex.open(copied, embedder=embedder) as index:
        assert index.search("list_files", mode="dense")[0].source == source()
    assert embedder.document_calls == 1


def test_cli_rejects_replacing_its_input_snapshot(tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("original snapshot", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", ["retrieval", str(snapshot), "question", "--save-index", str(snapshot)]
    )
    with pytest.raises(SystemExit) as error:
        retrieval.main()
    assert error.value.code == 2
    assert "must differ" in capsys.readouterr().err
    assert snapshot.read_text(encoding="utf-8") == "original snapshot"


def test_whitespace_only_snapshot_reopens_with_its_embedding_model(tmp_path):
    database = tmp_path / "empty.sqlite3"
    embedder = CountingEmbedder()
    empty = replace(source(), content=" \n", size=2, line_count=1)
    with retrieval.SearchIndex([empty], embedder=embedder) as index:
        index.save(database)
    with retrieval.SearchIndex.open(database, embedder=embedder) as reopened:
        assert reopened.chunk_count == 0
        assert reopened.search("question", mode="dense") == []
    assert embedder.document_calls == 0
