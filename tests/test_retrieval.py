"""Check the Phase 2 search CLI against Phase 1's snapshot format."""

import json
from dataclasses import asdict

import pytest

from backend import retrieval
from backend.sources import SourceRecord

COMMIT = "a" * 40


def _source(path: str, content: str, language: str) -> SourceRecord:
    return SourceRecord(
        owner="octocat",
        repository="example",
        commit_sha=COMMIT,
        path=path,
        blob_sha="b" * 40,
        source_url=f"https://github.com/octocat/example/blob/{COMMIT}/{path}",
        content=content,
        language=language,
        size=len(content.encode()),
        line_count=content.count("\n"),
    )


def test_search_cli_ranks_exact_symbol_and_returns_pinned_lines(tmp_path, monkeypatch, capsys):
    source = _source("filters.py", "# Note\n\ndef is_candidate():\n    return True\n", "python")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(
        json.dumps(
            {
                "snapshot": {"owner": "octocat", "repository": "example", "commit_sha": COMMIT},
                "sources": [
                    asdict(_source("README.md", "See is_candidate.\n", "markdown")),
                    asdict(source),
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        ["retrieval", str(snapshot), '("is_candidate"*)', "--limit", "1"],
    )

    retrieval.main()

    assert json.loads(capsys.readouterr().out) == [
        {
            "path": source.path,
            "symbol": "is_candidate",
            "start_line": 3,
            "end_line": 4,
            "source_url": source.source_url + "#L3-L4",
            "content": "def is_candidate():\n    return True\n",
        }
    ]


def test_file_and_unicode_symbol_queries_return_source_text():
    source = _source(
        "filters.py", "def other():\n    pass\n\n\ndef straße():\n    pass\n", "python"
    )
    assert retrieval.search_sources([source], "filters.py", limit=1)[0].content.strip()
    assert retrieval.search_sources([source], "straße", limit=1)[0].symbol == "straße"


@pytest.mark.parametrize(
    ("snapshot_sha", "source_ref", "message"),
    [
        ("c" * 40, COMMIT, "does not belong"),
        (COMMIT, "main", "citation does not match"),
    ],
)
def test_search_rejects_sources_or_citations_from_a_different_ref(
    tmp_path, snapshot_sha, source_ref, message
):
    snapshot = tmp_path / "snapshot.json"
    source = asdict(_source("README.md", "Example\n", "markdown"))
    source["source_url"] = f"https://github.com/octocat/example/blob/{source_ref}/README.md"
    snapshot.write_text(
        json.dumps(
            {
                "snapshot": {"owner": "octocat", "repository": "example", "commit_sha": snapshot_sha},
                "sources": [source],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        retrieval.load_snapshot_sources(snapshot)
