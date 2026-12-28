"""Validate the public portfolio fixture without contacting GitHub."""

import json
import re
from pathlib import Path, PurePosixPath


def test_portfolio_fixture_is_pinned_and_covers_comparisons_and_abstention():
    fixture = json.loads(
        (Path(__file__).resolve().parents[1] / "data/evaluation/portfolio.json").read_text(encoding="utf-8")
    )
    snapshots = fixture["snapshots"]
    repositories = {item["repository"] for item in snapshots}
    assert len(repositories) == len(snapshots) == 7
    assert all(re.fullmatch(r"[0-9a-f]{40}", item["commit_sha"]) for item in snapshots)
    questions = fixture["questions"]
    assert len({item["id"] for item in questions}) == len(questions) == 15
    assert sum(item["decision"] == "abstain" for item in questions) >= 2
    for question in questions:
        assert question["facts"] and question["question"]
        assert set(question.get("repositories", repositories)) <= repositories
        assert bool(question["sources"]) == (question["decision"] == "answer")
        for source in question["sources"]:
            assert source["repository"] in repositories
            path = PurePosixPath(source["path"])
            assert not path.is_absolute() and ".." not in path.parts
        if question["category"] == "cross-file":
            assert len(question["sources"]) >= 2
    assert any(
        len({source["repository"] for source in question["sources"]}) > 1
        for question in questions
    )
