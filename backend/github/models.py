"""Data structures returned by the GitHub integration."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GitHubRepository:
    """Public repository metadata from a GitHub profile."""

    owner: str
    name: str
    default_branch: str
    fork: bool
    size: int


@dataclass(frozen=True, slots=True)
class GitHubFile:
    """A file tracked in a specific revision of a GitHub repository."""

    path: str
    sha: str
    size: int | None
    url: str
    mode: str = "100644"


@dataclass(frozen=True, slots=True)
class GitHubSnapshot:
    """A complete, path-ordered listing resolved from one requested ref."""

    owner: str
    repository: str
    ref: str
    commit_sha: str
    files: tuple[GitHubFile, ...]
