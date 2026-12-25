# AskRepo
Rag to chat with my Repos

## Ingest a GitHub snapshot

AskRepo uses Python 3.13 and uv. Install the locked dependencies, then list
files or download source records:

```sh
uv sync --locked
uv run python main.py OWNER REPOSITORY --ref main
uv run python main.py OWNER REPOSITORY --ref main --ingestion-only
uv run python main.py OWNER REPOSITORY --ref main --ingest
```

`--ref` accepts a branch, tag, or commit SHA and defaults to `HEAD`.
`--ingestion-only` previews selection from file metadata. `--ingest` emits a
JSON object with the requested ref and resolved snapshot under `snapshot`,
path-ordered text records under `sources`, and excluded paths and reasons
under `skipped`. To repeat an ingestion after a branch or tag moves, pass the
reported commit SHA as `--ref`. Source records preserve original UTF-8 text,
downloaded byte count, LF-based line count, and commit-pinned GitHub URLs.

The initial corpus includes Markdown, Python, YAML, `.python-version`,
`pyproject.toml`, Dockerfiles, and requirements text files. First-party
tests are included because they document expected behavior and boundary
cases. Environment, dependency, cache, and build directories are excluded.
Git submodules are outside the snapshot and symbolic links are skipped.

Files exceeding 1,000,000 bytes are skipped. The client applies the same
limit while reading each blob, even if the listing reports a smaller size
or no size. Unsupported file types, binary control bytes, and invalid UTF-8
have distinct skip reasons. A truncated or malformed tree, failed API
request, or blob digest mismatch exits with an error and emits no snapshot
JSON. Repo contents are held in memory for this phase, so start with a
small repository.

Public repositories can be read anonymously. Optionally set `GITHUB_TOKEN`
in the environment for a higher rate limit or to read repositories the
token can access. The CLI sends it in the GitHub authorization header and
does not include it in errors or output.

## Search a snapshot locally

Create the ignored `data/raw/` directory if needed, then save an ingestion
result and pass it to the keyword-search CLI:

```sh
uv run python main.py OWNER REPOSITORY --ref main --ingest > data/raw/snapshot.json
uv run python -m backend.retrieval data/raw/snapshot.json "GitHubClient" --limit 5
```

Search uses SQLite FTS5 and ranks excerpts with BM25. It builds a temporary
in-memory index of source excerpts, file paths, and symbols. Results include
original text and GitHub links to the exact commit and line ranges. Python
chunks follow top-level function and class boundaries when the source parses.
Markdown chunks use ATX headings, and other supported text uses bounded line
ranges. Run the search command against the same snapshot to compare queries
without fetching the repository again.

Keep snapshot JSON under `data/raw/` since it contains repository contents.

## Compare keyword and semantic search

Start Ollama locally with the Nomic embedding model. The default search stays
on BM25 and has no model dependency. Dense and hybrid modes send the same
source excerpts and their file paths and symbols to a loopback embedding
endpoint. They reuse the document vectors while the search index is open.
Dense search uses exact cosine similarity. Hybrid search combines the dense
and BM25 rankings with reciprocal rank fusion.

```sh
ollama pull nomic-embed-text
uv run python -m backend.retrieval data/raw/snapshot.json "What does list_files return?" --mode hybrid
```

The comparison verifies that the snapshot and fixture refer to the same
repository and commit. The bundled fixture uses the following snapshot:

```sh
uv run python main.py SimoneMugnai AskRepo --ref af1bd11154dbfc44339752dfbbd7e246fae82e05 --ingest > data/raw/askrepo-eval.json
uv run python -m backend.evaluate_retrieval data/raw/askrepo-eval.json
```

The evaluator reports evidence coverage at ten chunks per query by default.
An answerable question counts as a hit if an expected path appears. Cross-file
questions require every listed path. The report includes ranked citations for
abstention fixtures and excludes them from coverage totals, since this stage
measures retrieval. Warm timings include query embedding for dense and hybrid
search. Keep saved reports under the ignored `data/evaluations/` directory.

A local llama.cpp server also works. Serve the Nomic v1.5 GGUF with embeddings
and mean pooling, using `--alias nomic-embed-text` and `--host 127.0.0.1`.
Pass its root URL with `--embedding-url`, for example
`--embedding-url http://127.0.0.1:8080`.
[Nomic v1.5 GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)

## Save an index for later searches

Save the chunks, vectors, keyword index, and source metadata in a local
SQLite file when building the index:

```sh
uv run python -m backend.retrieval data/raw/askrepo-eval.json "list_files" --mode hybrid --save-index data/processed/askrepo.sqlite3
uv run python -m backend.retrieval data/processed/askrepo.sqlite3 "What does list_files return?" --mode hybrid --stored
```

Reopening uses the stored chunks and document vectors. Dense and hybrid
queries still need the local model to embed the question. BM25 can search
the saved index without a running model:

```sh
uv run python -m backend.retrieval data/processed/askrepo.sqlite3 "GitHubClient" --stored
```

The database records the model name, vector dimensions, original text,
commit, and line citations. It checks these when reopening. Keep the same
weights behind the recorded model name, and rebuild after changing models
or ingesting another revision. Saving creates a complete replacement file
before replacing the previous index. Store index files in the ignored
`data/processed/` directory.

## Tests and CI

GitHub Actions runs these same commands on pushes and pull requests. Tests
mock GitHub responses and need no credentials or model services.

```sh
uv sync --locked
uv run --locked python -m pytest tests/test_github_client.py tests/test_github_filters.py tests/test_ingestion.py tests/test_evaluation_fixtures.py
uv run --locked python -m pytest
```

## Evaluation fixtures

`data/evaluation/askrepo.json` contains 12 manually reviewed questions about
the AskRepo repository at the commit recorded in the fixture. Each entry
has an ID, category, question, expected decision (`answer` or `abstain`),
expected facts, and acceptable repo-relative source paths. Answerable
cross-file questions list the files needed to support the expected facts.
Abstention cases describe the evidence gap and use an empty source list.

To extend the set, add questions with unique IDs and review the facts and
paths against the pinned commit. When evaluating a new revision, pin a new
snapshot and recheck its questions and sources. The fixture test validates
the structure and checks that cited paths are eligible for ingestion.
