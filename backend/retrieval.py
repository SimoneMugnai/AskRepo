"""Search one ingested snapshot locally with BM25, dense vectors, or both."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Iterable
from contextlib import nullcontext
from math import sumprod
from pathlib import Path

from backend.chunking import SourceChunk, chunk_source
from backend.embeddings import DEFAULT_EMBEDDING_URL, DEFAULT_MODEL, EmbeddingError, LocalEmbedder
from backend.sources import SourceRecord, github_source_url

SEARCH_MODES = ("bm25", "dense", "hybrid")
RRF_K = 60


class SearchIndex:
    """Reuse one set of chunks, a BM25 index, and optional document vectors."""

    def __init__(
        self, sources: Iterable[SourceRecord], *, embedder: LocalEmbedder | None = None
    ) -> None:
        self._chunks = [
            chunk for source in sources for chunk in chunk_source(source) if chunk.content.strip()
        ]
        self._embedder = embedder
        self._vectors = []
        if embedder is not None and self._chunks:
            documents = [
                f"{chunk.source.path}\n{chunk.symbol}\n{chunk.content}" for chunk in self._chunks
            ]
            self._vectors = embedder.embed_documents(documents)

        self._db = sqlite3.connect(":memory:")
        try:
            self._db.execute(
                """
                CREATE VIRTUAL TABLE code USING fts5(
                    path, symbol, content, tokenize = "unicode61 tokenchars '_'"
                )
                """
            )
            self._db.executemany(
                "INSERT INTO code (path, symbol, content) VALUES (?, ?, ?)",
                ((chunk.source.path, chunk.symbol, chunk.content) for chunk in self._chunks),
            )
        except sqlite3.Error:
            self._db.close()
            raise

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def __enter__(self) -> SearchIndex:
        return self

    def __exit__(self, *args: object) -> None:
        self._db.close()

    def search(self, question: str, *, mode: str = "bm25", limit: int = 8) -> list[SourceChunk]:
        if limit < 1:
            raise ValueError("The result limit must be positive.")
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode: {mode!r}.")
        if mode != "bm25" and self._embedder is None:
            raise EmbeddingError("Dense and hybrid search require a local embedding model.")
        if not question.strip() or not self._chunks:
            return []

        if mode == "bm25":
            order = self._rank_bm25(question, limit)
        elif mode == "dense":
            order = self._rank_dense(question)
        else:
            order = _fuse(self._rank_bm25(question, self.chunk_count), self._rank_dense(question))
        return [self._chunks[index] for index in order[:limit]]

    def _rank_bm25(self, question: str, limit: int) -> list[int]:
        # Quote every term so question text is never interpreted as FTS syntax.
        words = dict.fromkeys(re.findall(r"\w+", question))
        if not words:
            return []
        terms = " OR ".join(f'"{word}"' for word in words)
        matches = self._db.execute(
            """
            SELECT rowid FROM code
            WHERE code MATCH ?
            ORDER BY bm25(code, 5.0, 4.0, 1.0), path, rowid
            LIMIT ?
            """,
            (terms, limit),
        )
        return [row_id - 1 for (row_id,) in matches]

    def _rank_dense(self, question: str) -> list[int]:
        assert self._embedder is not None
        query = self._embedder.embed_query(question)
        if len(query) != len(self._vectors[0]):
            raise EmbeddingError("The model returned incompatible query and document vectors.")
        # The adapter normalizes both vectors, so their dot product is cosine similarity.
        scores = [sumprod(query, vector) for vector in self._vectors]
        return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def _fuse(*rankings: list[int]) -> list[int]:
    """Fuse reciprocal ranks over the union of the two ranked lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))


def search_sources(
    sources: Iterable[SourceRecord], question: str, *, limit: int = 8
) -> list[SourceChunk]:
    """Rank source excerpts using weighted path, symbol, and content matches."""
    with SearchIndex(sources) as index:
        return index.search(question, limit=limit)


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
    parser.add_argument("--mode", choices=SEARCH_MODES, default="bm25")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Nomic embedding model name")
    parser.add_argument("--embedding-url", default=DEFAULT_EMBEDDING_URL, help="Loopback server URL")
    args = parser.parse_args()
    try:
        sources = load_snapshot_sources(args.snapshot)
        model = (
            nullcontext()
            if args.mode == "bm25"
            else LocalEmbedder(model=args.model, base_url=args.embedding_url)
        )
        with model as embedder, SearchIndex(sources, embedder=embedder) as index:
            results = index.search(args.question, mode=args.mode, limit=args.limit)
    except (OSError, ValueError, sqlite3.Error, EmbeddingError) as error:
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
