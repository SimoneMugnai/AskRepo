# Local portfolio evaluation

The portfolio fixture in `data/evaluation/portfolio.json` pins seven public
repository snapshots. The local corpus has 107 supported files and 384 chunks.
It excludes forks by default. Local generated indexes and raw reports remain
under ignored `data/processed/` and `data/evaluations/` directories.

## Retrieval

All three methods searched the same chunks, with top 10 results, on 13
answerable questions. Two abstention cases are excluded from retrieval scores.
Cross-file hits require every expected source file.

| Method | Expected-source hits | Cross-file hits |
| --- | --- | --- |
| BM25 | 10/13 | 1/3 |
| Nomic dense | 11/13 | 2/3 |
| Hybrid, reciprocal rank fusion | 12/13 | 2/3 |

Hybrid is the application default. These scores measure evidence coverage;
they do not establish factual answer correctness. In particular, raw hybrid
retrieval still missed a source in the cross-project comparison. The chat path
separately balances excerpts across explicitly compared repositories.

## Generated answers

Manual review compares the actual answer with fixture facts and cited excerpts,
including incorrect extra claims. Valid citation identifiers alone are insufficient.

| Local generator | Fully supported | Partial | Incorrect | Request failure |
| --- | --- | --- | --- | --- |
| Qwen2.5-Coder 3B Q4_K_M baseline | 11 | 3 | 1 | 0 |
| Qwen3 0.6B Q8_0 | 7 | 4 | 3 | 1 |

Each run attempted 15 questions, including two guarded abstentions. The 600M
run completed 14; the last Rust cross-file question timed out after 180 seconds.
Only five of its twelve completed answerable questions were fully supported.
It confused `NEO4J_PASSWORD` with `NEO4J_URI`, misdescribed Desk2Graph as a
time-series graph, and included KMeans among plotting libraries. Keep 3B as
the default; 600M is an optional smaller mode requiring careful verification.

This is not a controlled model-only comparison: the 600M run used expanded
small-file context and a smaller evidence budget. Both runs are small samples
on one portfolio. The older 3B run also misdescribed the cross-project comparison.
Neither score is a guarantee for new questions.

The 600M run predates the deterministic Python definition route. A separate
retest of `In AskRepo, where is GitHubClient defined?` with the current parser
returns only `backend/github/client.py`, line 14, instead of treating an import
in a test as another definition. This retest is not included in the raw score.
Compound questions retain the normal answer path. Full small source files are
now supplied as context where possible, but this alone did not fix the 600M
cross-project explanation.

## Reproduce and extend

Start the local models using the README, build the exact fixture snapshots,
then run:

```sh
uv run python -m backend.evaluate_retrieval data/raw/portfolio.json --fixture data/evaluation/portfolio.json
uv run python -m backend.evaluate_answers --fixture data/evaluation/portfolio.json --index data/processed/portfolio.sqlite3 --output data/evaluations/answers.json
```

For portable llama.cpp, add `--embedding-url http://127.0.0.1:18081` to either
command; add `--chat-url http://127.0.0.1:18082` and the matching `--chat-model`
to the answer command. The answer evaluator checkpoints after every question
and records failures without losing completed results. Never use an input
fixture or index path as the report destination.

Automated answer metrics measure decision and source matches. Fill manual
reviews separately before interpreting them as answer quality. New release
evaluation should rerun both models with identical context settings, extend
the question set beyond these 15 examples, and include cross-project questions
that the developer has not tuned against.
