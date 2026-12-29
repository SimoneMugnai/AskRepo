"""Select repository files that are useful to the ingestion pipeline."""

from pathlib import PurePosixPath

from .models import GitHubFile

MAX_FILE_SIZE = 1_000_000  # Bytes; avoid downloading unusually large files.
EXCLUDED_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
    }
)
LANGUAGE_BY_EXTENSION = {
    ".md": "markdown",
    ".py": "python",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".r": "r",
    ".rmd": "markdown",
    ".rs": "rust",
    ".toml": "toml",
    ".ipynb": "jupyter",
    ".json": "json",
    ".rst": "text",
}
LANGUAGE_BY_NAME = {
    ".python-version": "text",
    "dockerfile": "dockerfile",
    "pyproject.toml": "toml",
    "description": "text",
    "namespace": "r",
}


def is_ingestion_candidate(file: GitHubFile) -> bool:
    """Return whether a GitHub tree entry matches the initial selection rules."""
    return exclusion_reason(file) is None


def exclusion_reason(file: GitHubFile) -> str | None:
    """Filter metadata before download, including first-party test files."""
    path = PurePosixPath(file.path)
    if file.mode == "120000":
        return "symlink"
    if any(part.lower() in EXCLUDED_DIRECTORIES for part in path.parts[:-1]):
        return "excluded_directory"
    if language_for_path(file.path) is None:
        return "unsupported_type"
    if file.size is not None and file.size > MAX_FILE_SIZE:
        return "oversized"
    return None


def language_for_path(file_path: str) -> str | None:
    """Return the source language or format for a supported GitHub path."""
    path = PurePosixPath(file_path)
    name = path.name.lower()
    if name.startswith("requirements") and name.endswith(".txt"):
        return "requirements"
    return LANGUAGE_BY_NAME.get(name) or LANGUAGE_BY_EXTENSION.get(path.suffix.lower())
