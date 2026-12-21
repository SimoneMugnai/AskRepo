"""Validate the portable, pinned evaluation fixture format."""

import json
import re
from pathlib import Path, PurePosixPath

from backend.github.filters import is_ingestion_candidate
from backend.github.models import GitHubFile


FIXTURE = Path(__file__).resolve().parents[1] / "data/evaluation/askrepo.json"


def test_askrepo_fixture_is_valid() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[\w.-]+/[\w.-]+", fixture["repository"])
    assert re.fullmatch(r"[0-9a-f]{40}", fixture["commit"])
    questions = fixture["questions"]
    assert isinstance(questions, list) and len(questions) >= 10
    assert len({question["id"] for question in questions}) == len(questions)
    categories = [question["category"] for question in questions]
    assert set(categories) == {"lookup", "behavior", "configuration", "cross-file", "unanswerable"}
    assert categories.count("cross-file") >= 2
    assert categories.count("unanswerable") >= 2

    for question in questions:
        assert question["id"].strip()
        assert question["question"].strip()
        expected_decision = "abstain" if question["category"] == "unanswerable" else "answer"
        assert question["decision"] == expected_decision
        facts = question["facts"]
        assert isinstance(facts, list) and facts
        assert all(isinstance(fact, str) and fact.strip() for fact in facts)
        sources = question["sources"]
        assert isinstance(sources, list)
        if question["decision"] == "answer":
            assert sources
        else:
            assert not sources
        if question["category"] == "cross-file":
            assert len(set(sources)) >= 2
        for source in sources:
            path = PurePosixPath(source)
            assert not path.is_absolute() and ".." not in path.parts
            assert str(path) == source and "\\" not in source
            assert is_ingestion_candidate(GitHubFile(source, sha="", size=None, url=""))
