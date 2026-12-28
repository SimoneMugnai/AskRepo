"""Load supported source text from a pinned GitHub snapshot."""

import re
import json
from dataclasses import dataclass

from backend.github.client import GitHubClient
from backend.github.exceptions import BlobTooLargeError
from backend.github.filters import MAX_FILE_SIZE, exclusion_reason, language_for_path
from backend.github.models import GitHubSnapshot
from backend.sources import SourceRecord, github_source_url

_BINARY_CONTROL_BYTES = re.compile(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]")


@dataclass(frozen=True, slots=True)
class SkippedFile:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class IngestionResult:
    snapshot: GitHubSnapshot
    sources: tuple[SourceRecord, ...]
    skipped: tuple[SkippedFile, ...]


def ingest_repository(
    client: GitHubClient, owner: str, repository: str, ref: str = "HEAD"
) -> IngestionResult:
    """Return vetted text records and explicit skips in snapshot path order."""
    snapshot = client.resolve_snapshot(owner, repository, ref)
    sources: list[SourceRecord] = []
    skipped: list[SkippedFile] = []
    for file in snapshot.files:
        reason = exclusion_reason(file)
        if reason is not None:
            skipped.append(SkippedFile(file.path, reason))
            continue

        try:
            data = client.download_blob(owner, repository, file, max_bytes=MAX_FILE_SIZE)
        except BlobTooLargeError:
            skipped.append(SkippedFile(file.path, "oversized"))
            continue
        if _BINARY_CONTROL_BYTES.search(data):
            skipped.append(SkippedFile(file.path, "binary"))
            continue
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(SkippedFile(file.path, "invalid_utf8"))
            continue

        language = language_for_path(file.path)
        assert language is not None
        if language == "jupyter":
            try:
                notebook = json.loads(content)
                cells = notebook["cells"]
                if not isinstance(cells, list) or not all(
                    isinstance(cell, dict) and isinstance(cell.get("source"), (str, list))
                    and (
                        isinstance(cell["source"], str)
                        or all(isinstance(line, str) for line in cell["source"])
                    )
                    for cell in cells
                ):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                skipped.append(SkippedFile(file.path, "invalid_notebook"))
                continue
        sources.append(
            SourceRecord(
                owner=owner,
                repository=repository,
                commit_sha=snapshot.commit_sha,
                path=file.path,
                blob_sha=file.sha,
                source_url=github_source_url(owner, repository, snapshot.commit_sha, file.path),
                content=content,
                language=language,
                size=len(data),
                line_count=content.count("\n") + int(bool(content) and not content.endswith("\n")),
            )
        )
    return IngestionResult(snapshot, tuple(sources), tuple(skipped))
