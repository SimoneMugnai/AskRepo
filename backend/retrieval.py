"""Inspect the local BM25 retrieval baseline for one ingested snapshot."""

import argparse
import json
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from backend.chunking import SourceChunk, chunk_source
from backend.sources import SourceRecord, github_source_url


def search_sources(
    sources: Iterable[SourceRecord], question: str, *, limit: int = 8
) -> list[SourceChunk]:
    """Rank source excerpts using weighted path, symbol, and content matches."""
    if limit < 1:
        raise ValueError("The result limit must be positive.")
    # Quote every term so question text is never interpreted as FTS syntax.
    words = dict.fromkeys(re.findall(r"\w+", question))
    if not words:
        return []
    terms = " OR ".join(f'"{word}"' for word in words)

    chunks = [
        chunk for source in sources for chunk in chunk_source(source) if chunk.content.strip()
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            """
            CREATE VIRTUAL TABLE code USING fts5(
                path, symbol, content, tokenize = "unicode61 tokenchars '_'"
            )
            """
        )
        db.executemany(
            "INSERT INTO code (path, symbol, content) VALUES (?, ?, ?)",
            ((chunk.source.path, chunk.symbol, chunk.content) for chunk in chunks),
        )
        matches = db.execute(
            """
            SELECT rowid FROM code
            WHERE code MATCH ?
            ORDER BY bm25(code, 5.0, 4.0, 1.0), path, rowid
            LIMIT ?
            """,
            (terms, limit),
        )
        return [chunks[row_id - 1] for (row_id,) in matches]


def load_snapshot_sources(path: Path) -> list[SourceRecord]:
    """Read source records emitted by the Phase 1 ingestion CLI."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("Expected an ingestion JSON object with a sources list.")
    snapshot = payload.get("snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("The ingestion JSON is missing snapshot metadata.")
    commit_sha = snapshot.get("commit_sha")
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise ValueError("The snapshot is missing a full commit SHA.")
    owner, repository = snapshot.get("owner"), snapshot.get("repository")
    if not isinstance(owner, str) or not isinstance(repository, str):
        raise ValueError("The snapshot is missing its repository identity.")

    sources = []
    for entry in payload["sources"]:
        try:
            source = SourceRecord(**entry)
        except TypeError:
            raise ValueError("The snapshot contains an invalid source record.") from None
        if (
            source.commit_sha != commit_sha
            or source.owner != owner
            or source.repository != repository
        ):
            raise ValueError("A source record does not belong to the declared snapshot.")
        if not all(
            isinstance(value, str)
            for value in (source.path, source.language, source.content, source.source_url)
        ):
            raise ValueError("The snapshot contains an invalid text source.")
        if source.source_url != github_source_url(owner, repository, commit_sha, source.path):
            raise ValueError("A source citation does not match the declared snapshot.")
        sources.append(source)
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="JSON emitted by main.py --ingest")
    parser.add_argument("question", help="Search terms or a question")
    parser.add_argument("--limit", type=int, default=8, help="Maximum excerpts to return")
    args = parser.parse_args()
    try:
        sources = load_snapshot_sources(args.snapshot)
        results = search_sources(sources, args.question, limit=args.limit)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"error: {error}\n")

    print(
        json.dumps(
            [
                {
                    "path": chunk.source.path,
                    "symbol": chunk.symbol,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "source_url": chunk.source_url,
                    "content": chunk.content,
                }
                for chunk in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
