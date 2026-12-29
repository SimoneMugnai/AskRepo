# AskRepo development plan

## Goal

Build a local chatbot that answers questions about the structure and purpose of selected public GitHub repositories. Answers should point to the pinned source files they use. The current application supports a portfolio of repositories.

RAG means finding relevant pieces of repository content first and giving them to a language model as context for its answer.

## Where we are

- Phase 1 resolves a ref to a commit, requires a complete tree, and downloads selected text with a per-file byte cap. The CLI emits commit-pinned source records and explicit skip reasons.
- The potential corpus includes first-party tests. A small, manually reviewed JSON question set is pinned to a known AskRepo commit.
- The GitHub Actions workflow installs locked dependencies and runs focused and full pytest suites using mocked API responses.
- Phase 2 now supports citable chunks, local Nomic embeddings, exact cosine search, BM25, and reciprocal rank fusion. SQLite saves the chunks, vectors, keyword index, and pinned source metadata for later searches.
- Local answer generation, FastAPI, Streamlit chat, repository filtering, and short follow-up history are implemented. The saved portfolio contains seven original public repositories, 107 supported files, and 384 chunks; public forks are excluded by default.
- Fifteen portfolio fixtures cover lookup, behavior, configuration, cross-file, cross-repository, and abstention cases. Raw retrieval finds an expected source for 10/13 answerable questions with BM25, 11/13 with dense search, and 12/13 with hybrid search at top 10. These are source-hit metrics, not factual-answer scores.
- Real answer review remains necessary: the 3B baseline produced incomplete and incorrect explanations despite valid source references. The optional 600M model also makes factual errors and is not the quality default. Small complete source files are now expanded as answer context; explicit Python definition lookups use AST rather than model guesses.

## Architecture and approach

The implementation has an offline ingestion pipeline, an online retrieval and answer pipeline, and an evaluation runner using the same chat path. SQLite stores pinned source text, FTS5 keyword indexes, and local embedding vectors. Exact cosine search and reciprocal rank fusion are sufficient for the current corpus. Local Ollama or cached llama.cpp serves models; FastAPI and Streamlit provide chat. Qdrant, LangChain, GraphRAG and Ragas are not required dependencies. Add a graph or vector service only when measured retrieval quality or corpus size justifies the cost.

## Working together

Each item below is a suggested small PR, which can contain one or a few focused commits. Agree on the interface and owner before parallel work; avoid changing the same files in parallel where possible. Each PR should describe what, where and why, include appropriate checks and a short way to try the change, and update documentation when behavior changes. Merge frequently and start dependent work from the updated main branch. Never commit tokens, downloaded private data or local indexes.

## Phase 1: Repository ingestion and evaluation fixtures

1. **Reliable snapshot** — Resolve the ref once and read its tree by SHA. Reject truncated and malformed trees.
2. **Selection and download** — Keep the existing source and configuration types, include first-party tests and `.python-version`, and read immutable blobs with a byte limit. Verify the blob digest and report why a file was skipped.
3. **Source records** — Export original UTF-8 text with repository, commit, path, blob SHA, source URL, byte count, and line count.
4. **Evaluation fixtures and CI** — Maintain reviewed questions and evidence tied to a commit. Validate them in the focused suite and run the full suite on pushes and pull requests.

## Phase 2: First working RAG slice

5. **Citable chunks** — Split pinned Python, Markdown, and configuration text into bounded excerpts with original line ranges. Fall back to line-based chunking if Python parsing fails.
6. **Keyword baseline** — Rank chunks with SQLite FTS5 BM25 from a saved ingestion artifact. Inspect the matching excerpts and line citations through the CLI.
7. **Answer with sources** — Send retrieved context and the question to Ollama. Return an answer with repository and file references, or abstain if the retrieved evidence is insufficient. Treat repository content as untrusted data.
8. **Dense and hybrid search** — Embed the same chunks and questions with one local model. Compare exact cosine search and rank fusion against BM25 using the same fixture questions. Consider a vector service only when corpus size or latency calls for one.
9. **Minimal chat** — Expose the answer service through a small FastAPI endpoint and Streamlit chat if browser chat is in scope after the retrieval and answer checks.

## Phase 3: Measure and improve

11. **Evaluation examples** — Extend the Phase 1 fixtures toward the diagram's 30–50 questions across single-repo, cross-repo, architecture and out-of-scope cases.
12. **Evaluation runner** — Run the same answer path used by chat and save questions, answers, retrieved contexts and configuration as JSON or CSV. Record a baseline before improving retrieval.
13. **Better parsing** — In separate PRs, split Markdown by headings and extract Python functions, classes, imports and docstrings using AST. Add YAML/config handling where it improves the examples.
14. **Multiple repositories** — Index more than one repository, add repository filtering and test both scoped and cross-repository questions. Preserve the revision in citations so links remain stable.
15. **Incremental updates** — Compare file SHA or content hashes, update changed files and remove deleted files and stale chunks. Ensure interrupted indexing can be rerun safely.
16. **Retrieval experiments** — Continue comparing the Phase 2 retrieval methods as the evaluation set grows.
17. **Parent and child chunks** — Store small searchable chunks and their larger parent context, expand and deduplicate retrieved parents. Measure whether this improves answers enough to justify the extra store.
18. **Conversation and routing** — Add session history and follow-up question rewriting; separately add repository routing if explicit selection is insufficient. Check that a question does not accidentally search the wrong repository.
19. **Optional enhancements** — Evaluate file/repository summary cards, reranking, streaming responses, Ragas metrics and a separate model judge in individual PRs. Keep only improvements supported by the evaluation results and available hardware.

## Decisions to make as work progresses

- Which additional repositories and languages should be supported after the initial Python and documentation corpus?
- Which local models fit the available hardware, and what setup is acceptable for contributors?
- Should private repositories be supported initially? Define token handling and local data retention before indexing them.
- What source-link format and minimum citation detail should the chat display?
- Which evaluation results are good enough for the first release? Review answers manually as well as using automated scores.
