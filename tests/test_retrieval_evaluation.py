"""Exercise evidence scoring without a model server."""

import json
from dataclasses import asdict

import pytest

from backend import evaluate_retrieval as evaluation
from backend.chunking import chunk_source
from backend.sources import SourceRecord, github_source_url


def test_comparison_scores_cross_file_evidence_and_requires_pinned_fixture(tmp_path, monkeypatch):
    commit = "a" * 40
    sources = [
        SourceRecord(
            owner="octocat", repository="example", commit_sha=commit, path=path,
            blob_sha="b" * 40, source_url=github_source_url("octocat", "example", commit, path),
            content="evidence", language="text", size=8, line_count=1,
        )
        for path in ("client.py", "models.py")
    ]
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({
        "snapshot": {"owner": "octocat", "repository": "example", "commit_sha": commit},
        "sources": [asdict(source) for source in sources],
    }), encoding="utf-8")
    fixture = {
        "repository": "octocat/example",
        "commit": commit,
        "questions": [
            {
                "id": "q08", "question": "Where is the return model defined?",
                "decision": "answer", "category": "cross-file",
                "sources": ["client.py", "models.py"],
            },
            {
                "id": "q11", "question": "Where is the deployment URL?",
                "decision": "abstain", "category": "unanswerable", "sources": [],
            },
        ],
    }
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    class FakeIndex:
        def __init__(self, records, *, embedder):
            self.chunks = [chunk_source(source)[0] for source in records]
            self.summary = {"source_count": len(records), "chunk_count": len(self.chunks)}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def search(self, question, *, mode, limit, repositories):
            assert question in {item["question"] for item in fixture["questions"]}
            assert limit == 10
            assert repositories is None
            return self.chunks[:1] if mode == "bm25" else self.chunks

    monkeypatch.setattr(evaluation, "SearchIndex", FakeIndex)
    report = evaluation.evaluate_retrieval(snapshot, fixture_path, None)
    assert (report["repository"], report["commit"]) == ("octocat/example", commit)
    assert report["unscored_abstentions"] == ["q11"]
    assert report["cross_file_count"] == 1
    assert {
        mode: (metrics["hits"], metrics["cross_file_hits"])
        for mode, metrics in report["modes"].items()
    } == {
        "bm25": (0, 0),
        "dense": (1, 1),
        "hybrid": (1, 1),
    }
    abstention = report["questions"][1]["modes"]["dense"]
    assert abstention["hit"] is None and abstention["ranked_citations"]
    modes = report["questions"][0]["modes"]
    assert modes["bm25"]["expected_path_ranks"] == {"client.py": 1, "models.py": None}
    assert modes["hybrid"]["expected_path_ranks"] == {"client.py": 1, "models.py": 2}

    fixture["commit"] = "c" * 40
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    with pytest.raises(ValueError, match="must match"):
        evaluation.evaluate_retrieval(snapshot, fixture_path, None)


def test_portfolio_evaluation_requires_pinned_repositories_and_qualifies_evidence(tmp_path):
    revisions = {"alpha": "a" * 40, "beta": "b" * 40}
    sources = [
        SourceRecord(
            owner="octocat", repository=repository, commit_sha=commit, path="README.md",
            blob_sha="c" * 40, source_url=github_source_url("octocat", repository, commit, "README.md"),
            content="Shared architecture", language="markdown", size=19, line_count=1,
        )
        for repository, commit in revisions.items()
    ]
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({
        "snapshots": [
            {"owner": "octocat", "repository": repository, "commit_sha": commit}
            for repository, commit in revisions.items()
        ],
        "sources": [asdict(source) for source in sources],
    }), encoding="utf-8")
    fixture_path = tmp_path / "fixture.json"
    fixture = {
        "snapshots": [
            {"repository": f"octocat/{repository}", "commit_sha": commit}
            for repository, commit in reversed(list(revisions.items()))
        ],
        "questions": [
            {
                "id": "cross", "question": "Shared architecture",
                "decision": "answer", "category": "cross-file",
                "sources": [
                    {"repository": f"octocat/{name}", "path": "README.md"} for name in revisions
                ],
            },
            {
                "id": "scoped", "question": "Shared architecture",
                "decision": "answer", "category": "lookup",
                "repositories": ["octocat/beta"],
                "sources": [{"repository": "octocat/beta", "path": "README.md"}],
            },
        ],
    }
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    class FakeEmbedder:
        def embed_documents(self, documents):
            return [[1.0, 0.0] for _ in documents]

        def embed_query(self, query):
            return [1.0, 0.0]

    report = evaluation.evaluate_retrieval(snapshot, fixture_path, FakeEmbedder(), limit=1)
    assert report["repositories"] == [
        {"repository": f"octocat/{name}", "commit_sha": commit, "source_count": 1}
        for name, commit in revisions.items()
    ]
    cross, scoped = report["questions"]
    for mode in evaluation.SEARCH_MODES:
        assert cross["modes"][mode]["hit"] is False
        assert cross["modes"][mode]["expected_path_ranks"] == {
            "octocat/alpha:README.md": 1, "octocat/beta:README.md": None
        }
        assert scoped["modes"][mode]["hit"] is True
        assert scoped["modes"][mode]["expected_path_ranks"] == {"octocat/beta:README.md": 1}
        assert "/beta/" in scoped["modes"][mode]["ranked_citations"][0]

    fixture["snapshots"].pop()
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    with pytest.raises(ValueError, match="must match"):
        evaluation.evaluate_retrieval(snapshot, fixture_path, FakeEmbedder())
