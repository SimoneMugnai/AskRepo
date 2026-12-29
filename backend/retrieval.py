"""Search one ingested snapshot locally with BM25, dense vectors, or both."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sqlite3
import tempfile
import tomllib
from collections.abc import Iterable
from contextlib import closing, nullcontext
from dataclasses import asdict
from math import sumprod
from pathlib import Path, PurePosixPath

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
        self._sources = list(sources)
        self._chunks = [
            chunk for source in self._sources for chunk in chunk_source(source) if chunk.content.strip()
        ]
        self._embedder = embedder
        self._embedding_model = getattr(embedder, "model", None)
        self._vectors = []
        if embedder is not None and self._chunks:
            documents = [
                f"{chunk.source.owner}/{chunk.source.repository}\n"
                f"{chunk.source.path}\n{chunk.symbol}\n{chunk.content}"
                for chunk in self._chunks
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
            self._db.commit()
        except sqlite3.Error:
            self._db.close()
            raise

    def save(self, path: Path) -> None:
        """Atomically save chunks, vectors, model name, and their source snapshot."""
        if not self._sources:
            raise ValueError("An empty source snapshot cannot be saved.")
        identities = sorted({
            (source.owner, source.repository, source.commit_sha) for source in self._sources
        })
        snapshot = {
            "snapshots": [
                dict(zip(("owner", "repository", "commit_sha"), identity))
                for identity in identities
            ],
            "sources": [asdict(source) for source in self._sources],
        }
        _snapshot_sources(snapshot)
        source_ids = {source: index for index, source in enumerate(self._sources)}
        metadata = {
            "version": 2,
            "model": self._embedding_model,
            "dimension": len(self._vectors[0]) if self._vectors else None,
            "snapshot": snapshot,
        }
        if self._vectors and not metadata["model"]:
            raise ValueError("The embedding model must have a name before its vectors can be saved.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        os.close(handle)
        try:
            with closing(sqlite3.connect(temporary)) as db:
                self._db.backup(db)
                with db:
                    db.execute("CREATE TABLE IF NOT EXISTS metadata (payload TEXT NOT NULL)")
                    db.execute(
                        """CREATE TABLE IF NOT EXISTS chunks (
                            id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL,
                            start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
                            content TEXT NOT NULL, symbol TEXT NOT NULL, vector TEXT
                        )"""
                    )
                    db.execute("DELETE FROM metadata")
                    db.execute("DELETE FROM chunks")
                    db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(metadata),))
                    db.executemany(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            (
                                index + 1, source_ids[chunk.source], chunk.start_line, chunk.end_line,
                                chunk.content, chunk.symbol,
                                json.dumps(self._vectors[index]) if self._vectors else None,
                            )
                            for index, chunk in enumerate(self._chunks)
                        ),
                    )
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def open(cls, path: Path, *, embedder: LocalEmbedder | None = None) -> SearchIndex:
        """Open a saved index without invoking document embedding or chunking."""
        self = cls.__new__(cls)
        self._db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = self._db.execute("SELECT payload FROM metadata").fetchall()
            if len(rows) != 1:
                raise ValueError("The saved index metadata is incomplete.")
            metadata = json.loads(rows[0][0])
            if metadata.get("version") not in {1, 2}:
                raise ValueError("The saved index version is unsupported.")
            self._sources = _snapshot_sources(metadata["snapshot"])
            if not self._sources:
                raise ValueError("The saved index contains no source records.")
            model = metadata["model"]
            if model is not None and (not isinstance(model, str) or not model):
                raise ValueError("The saved index has an invalid embedding model name.")
            if embedder is not None and model != embedder.model:
                raise EmbeddingError("Use the embedding model recorded in the saved index.")
            self._embedder = embedder
            self._embedding_model = model
            self._chunks = []
            self._vectors = []
            dimension = metadata["dimension"]
            if dimension is not None and (
                type(dimension) is not int or dimension < 1 or model is None
            ):
                raise ValueError("The saved index has an invalid vector dimension.")
            for row in self._db.execute("SELECT * FROM chunks ORDER BY id"):
                index, source_id, start, end, content, symbol, raw_vector = row
                if (
                    index != len(self._chunks) + 1
                    or type(source_id) is not int
                    or not 0 <= source_id < len(self._sources)
                    or type(start) is not int or type(end) is not int
                    or start < 1 or end < start
                    or not isinstance(content, str) or not content.strip()
                    or not isinstance(symbol, str)
                ):
                    raise ValueError("The saved index contains an invalid chunk.")
                source = self._sources[source_id]
                lines = source.content.split("\n")
                span = "\n".join(lines[start - 1:end])
                if end < len(lines):
                    span += "\n"
                if end > source.line_count or content not in span:
                    raise ValueError("A saved chunk does not match its source lines.")
                self._chunks.append(SourceChunk(source, start, end, content, symbol))
                if model is not None:
                    vector = json.loads(raw_vector)
                    if (
                        not isinstance(vector, list) or not vector
                        or any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)
                        or abs(math.hypot(*vector) - 1) > 1e-6
                        or len(vector) != dimension
                    ):
                        raise ValueError("The saved index contains an invalid vector.")
                    self._vectors.append(tuple(vector))
                elif raw_vector is not None:
                    raise ValueError("The saved index has vectors without a model name.")
            indexed = self._db.execute(
                "SELECT rowid, path, symbol, content FROM code ORDER BY rowid"
            ).fetchall()
            expected = [
                (index + 1, chunk.source.path, chunk.symbol, chunk.content)
                for index, chunk in enumerate(self._chunks)
            ]
            if indexed != expected:
                raise ValueError("The saved keyword index does not match its chunks.")
        except (sqlite3.Error, ValueError, TypeError, KeyError, AttributeError) as error:
            self._db.close()
            raise ValueError(f"Could not open the saved index: {error}") from None
        except EmbeddingError:
            self._db.close()
            raise
        return self

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def summary(self) -> dict:
        repositories = {}
        for source in self._sources:
            name = f"{source.owner}/{source.repository}"
            if name not in repositories:
                repositories[name] = {
                    "repository": name, "commit_sha": source.commit_sha, "source_count": 0
                }
            repositories[name]["source_count"] += 1
        return {
            "repositories": [repositories[name] for name in sorted(repositories)],
            "source_count": len(self._sources),
            "chunk_count": self.chunk_count,
        }

    def __enter__(self) -> SearchIndex:
        return self

    def __exit__(self, *args: object) -> None:
        self._db.close()

    def overview_chunks(self, repositories: list[str]) -> list[SourceChunk]:
        """Provide one source excerpt per project for a portfolio overview."""
        selected = set(repositories)
        candidates = sorted(
            self._chunks,
            key=lambda chunk: (
                chunk.source.path.casefold() != "readme.md",
                Path(chunk.source.path).name not in {"main.py", "main.rs"},
                chunk.source.language not in {"markdown", "python", "rust", "r", "jupyter"},
                chunk.source.path, len(chunk.content.strip()) < 100, chunk.start_line,
            ),
        )
        chosen = {}
        for chunk in candidates:
            name = f"{chunk.source.owner}/{chunk.source.repository}"
            if name in selected:
                chosen.setdefault(name, chunk)
        return [chosen[name] for name in sorted(chosen)]

    def definitions(self, symbol: str, repositories: list[str]) -> list[SourceChunk]:
        """Locate Python definitions while excluding imports and call sites."""
        selected = set(repositories)
        matches = []
        for source in self._sources:
            if source.language != "python" or f"{source.owner}/{source.repository}" not in selected:
                continue
            try:
                tree = ast.parse(source.content)
            except (SyntaxError, RecursionError):
                continue
            lines = source.content.splitlines(keepends=True)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
                    matches.append(
                        SourceChunk(source, node.lineno, node.lineno, lines[node.lineno - 1], symbol)
                    )
        return matches

    def related_chunks(
        self, chunks: Iterable[SourceChunk], limit: int = 4, *, symbols: set[str] | None = None,
    ) -> list[SourceChunk]:
        """Find local definitions and declared entrypoints at the selected revisions."""
        selected = list(chunks)
        if limit <= 0 or not selected:
            return []
        by_revision = {}
        for source in self._sources:
            revision = (source.owner, source.repository, source.commit_sha)
            by_revision.setdefault(revision, {})[source.path] = source

        seen = set()
        related = []
        for chunk in selected:
            source = chunk.source
            files = by_revision.get((source.owner, source.repository, source.commit_sha), {})
            if source.path not in files:
                continue
            candidates = (
                _python_dependencies(chunk, files, symbols) if source.language == "python"
                else _cargo_dependencies(source, files)
            )
            for candidate in candidates:
                key = (candidate.source, candidate.start_line, candidate.end_line)
                if key not in seen:
                    related.append(candidate)
                    seen.add(key)
                    if len(related) >= limit:
                        return related
        return related

    def search(
        self, question: str, *, mode: str = "bm25", limit: int = 8,
        repositories: list[str] | None = None,
    ) -> list[SourceChunk]:
        if limit < 1:
            raise ValueError("The result limit must be positive.")
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode: {mode!r}.")
        if mode != "bm25" and self._embedder is None:
            raise EmbeddingError("Dense and hybrid search require a local embedding model.")
        selected = None
        if repositories is not None:
            selected = set(repositories)
            available = {item["repository"] for item in self.summary["repositories"]}
            if not selected or not selected <= available:
                raise ValueError("Select one or more repositories present in the index.")
        if not question.strip() or not self._chunks:
            return []

        if mode == "bm25":
            order = self._rank_bm25(question, self.chunk_count if selected else limit)
        elif mode == "dense":
            order = self._rank_dense(question)
        else:
            order = _fuse(self._rank_bm25(question, self.chunk_count), self._rank_dense(question))
        if selected is not None:
            order = [
                index for index in order
                if f"{self._chunks[index].source.owner}/{self._chunks[index].source.repository}"
                in selected
            ]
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


def _python_tree(source: SourceRecord) -> ast.Module | None:
    try:
        return ast.parse(source.content)
    except (SyntaxError, RecursionError):
        return None


def _python_dependencies(
    chunk: SourceChunk, files: dict[str, SourceRecord], symbols: set[str] | None,
) -> Iterable[SourceChunk]:
    source = chunk.source
    tree = _python_tree(source)
    if tree is None:
        return
    package = PurePosixPath(source.path).parent.parts
    imports = {}
    modules = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level <= len(package):
            prefix = package[: len(package) + 1 - node.level] if node.level else ()
            module = (*prefix, *node.module.split(".")) if node.module else prefix
            for alias in node.names:
                imports[alias.asname or alias.name] = (module, alias.name, bool(node.level))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module = tuple(alias.name.split("."))
                modules[alias.asname or alias.name] = module

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.returns:
            continue
        if symbols is not None and node.name not in symbols:
            continue
        if not chunk.start_line <= node.lineno <= chunk.end_line:
            continue
        annotation = node.returns
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except (SyntaxError, RecursionError):
                continue
        for reference in ast.walk(annotation):
            if isinstance(reference, ast.Name):
                module, name, relative = imports.get(reference.id, (None, reference.id, False))
            elif isinstance(reference, ast.Attribute):
                root = reference.value
                parts = []
                while isinstance(root, ast.Attribute):
                    parts.append(root.attr)
                    root = root.value
                if not isinstance(root, ast.Name):
                    continue
                qualifier = ".".join([root.id, *reversed(parts)])
                if qualifier in modules:
                    module, name, relative = modules[qualifier], reference.attr, False
                elif qualifier in imports:
                    parent, child, relative = imports[qualifier]
                    module, name = (*parent, child), reference.attr
                else:
                    continue
            else:
                continue
            target, target_tree = source, tree
            if module is not None:
                paths = ["/".join(module) + ".py", "/".join((*module, "__init__.py"))]
                if not relative:
                    paths += [f"src/{path}" for path in paths]
                target = next((files[path] for path in paths if path in files), None)
                if target is None:
                    continue
                target_tree = _python_tree(target)
                if target_tree is None:
                    continue
            for definition in target_tree.body:
                if isinstance(definition, ast.ClassDef) and definition.name == name:
                    start = min((item.lineno for item in definition.decorator_list), default=definition.lineno)
                    end = definition.end_lineno
                    content = "".join(target.content.splitlines(keepends=True)[start - 1:end])
                    if len(content) <= 6000:
                        yield SourceChunk(target, start, end, content, name)


def _cargo_dependencies(source: SourceRecord, files: dict[str, SourceRecord]) -> Iterable[SourceChunk]:
    path = PurePosixPath(source.path)
    if path.name != "Cargo.toml" and path.suffix != ".rs":
        return
    manifests = [source] if path.name == "Cargo.toml" else sorted(
        (file for name, file in files.items() if PurePosixPath(name).name == "Cargo.toml"),
        key=lambda file: file.path,
    )
    for manifest in manifests:
        try:
            bins = tomllib.loads(manifest.content).get("bin", [])
        except (ValueError, RecursionError):
            continue
        if not isinstance(bins, list):
            continue
        for entry in bins:
            declared = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(declared, str):
                continue
            entrypoint = files.get(str(PurePosixPath(manifest.path).parent / declared))
            if entrypoint is None:
                continue
            if source == manifest:
                candidates = chunk_source(entrypoint)
                if candidates:
                    yield next(
                        (item for item in candidates if re.search(r"\bfn\s+main\s*\(", item.content)),
                        candidates[0],
                    )
            elif source == entrypoint:
                candidates = chunk_source(manifest, max_lines=6000, max_chars=6000)
                if candidates:
                    yield next((item for item in candidates if declared in item.content), candidates[0])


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
    return _snapshot_sources(payload)


def _snapshot_sources(payload: object) -> list[SourceRecord]:
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("Expected an ingestion JSON object with a sources list.")
    snapshots = payload.get("snapshots", [payload.get("snapshot")])
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("The ingestion JSON is missing snapshot metadata.")
    revisions = {}
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            raise ValueError("The ingestion JSON is missing snapshot metadata.")
        commit_sha = snapshot.get("commit_sha")
        if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
            raise ValueError("The snapshot is missing a full commit SHA.")
        owner, repository = snapshot.get("owner"), snapshot.get("repository")
        if not isinstance(owner, str) or not isinstance(repository, str):
            raise ValueError("The snapshot is missing its repository identity.")
        if (owner, repository) in revisions:
            raise ValueError("Each repository must have one declared revision.")
        revisions[owner, repository] = commit_sha

    sources = []
    for entry in payload["sources"]:
        try:
            source = SourceRecord(**entry)
        except TypeError:
            raise ValueError("The snapshot contains an invalid source record.") from None
        if revisions.get((source.owner, source.repository)) != source.commit_sha:
            raise ValueError("A source record does not belong to the declared snapshot.")
        if not all(
            isinstance(value, str)
            for value in (source.path, source.language, source.content, source.source_url)
        ):
            raise ValueError("The snapshot contains an invalid text source.")
        if source.source_url != github_source_url(
            source.owner, source.repository, source.commit_sha, source.path
        ):
            raise ValueError("A source citation does not match the declared snapshot.")
        sources.append(source)
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Ingestion JSON, or a database with --stored")
    parser.add_argument("question", help="Search terms or a question")
    parser.add_argument("--limit", type=int, default=8, help="Maximum excerpts to return")
    parser.add_argument("--mode", choices=SEARCH_MODES, default="bm25")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Nomic embedding model name")
    parser.add_argument("--embedding-url", default=DEFAULT_EMBEDDING_URL, help="Loopback server URL")
    parser.add_argument("--repository", action="append", help="Limit search to owner/repository")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--save-index", type=Path, help="Save this snapshot index as a SQLite file")
    storage.add_argument("--stored", action="store_true", help="Search a saved SQLite index")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.save_index and args.save_index.resolve() == args.snapshot.resolve():
        parser.error("--save-index must differ from the input snapshot")
    try:
        sources = [] if args.stored else load_snapshot_sources(args.snapshot)
        model = (
            nullcontext()
            if args.mode == "bm25"
            else LocalEmbedder(model=args.model, base_url=args.embedding_url)
        )
        with model as embedder:
            index = (
                SearchIndex.open(args.snapshot, embedder=embedder)
                if args.stored
                else SearchIndex(sources, embedder=embedder)
            )
            with index:
                results = index.search(
                    args.question, mode=args.mode, limit=args.limit, repositories=args.repository
                )
                if args.save_index:
                    index.save(args.save_index)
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
