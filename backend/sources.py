"""Source records shared by ingestion and downstream consumers."""

from dataclasses import dataclass
from urllib.parse import quote


def github_source_url(owner: str, repository: str, commit_sha: str, path: str) -> str:
    """Build the file citation for a pinned GitHub source."""
    return f"https://github.com/{owner}/{repository}/blob/{commit_sha}/{quote(path)}"


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """Original text at a commit, with its byte size and LF-based line count."""

    owner: str
    repository: str
    commit_sha: str
    path: str
    blob_sha: str
    source_url: str
    content: str
    language: str
    size: int
    line_count: int
