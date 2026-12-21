"""Check the selection rules against representative repository paths."""

import pytest

from backend.github.filters import MAX_FILE_SIZE, is_ingestion_candidate
from backend.github.models import GitHubFile


@pytest.mark.parametrize(
    ("path", "size", "expected"),
    [
        ("README.md", 100, True),
        ("src/app.py", 100, True),
        (".github/workflows/ci.yml", 100, True),
        ("pyproject.toml", 100, True),
        ("requirements-dev.txt", 100, True),
        ("Dockerfile", 100, True),
        ("tests/test_app.py", 100, True),
        ("test/test_app.py", 100, True),
        ("project/.venv/lib/app.py", 100, False),
        ("node_modules/pkg/index.py", 100, False),
        ("dist/readme.md", 100, False),
        ("image.png", 100, False),
        ("src/large.py", MAX_FILE_SIZE + 1, False),
        ("src/limit.py", MAX_FILE_SIZE, True),
    ],
)
def test_ingestion_candidate(path: str, size: int, expected: bool) -> None:
    file = GitHubFile(path=path, sha="sha", size=size, url="url")
    assert is_ingestion_candidate(file) is expected
