# AskRepo development plan

## Goal

Build a local chatbot that answers questions about the structure and purpose of selected GitHub repositories. Answers should point to the files they use. Start with one public repository and a small end-to-end version, then add support for a portfolio of repositories.

RAG means finding relevant pieces of repository content first and giving them to a language model as context for its answer.

## Where we are

- Phase 1 resolves a ref to a commit, requires a complete tree, and downloads selected text with a per-file byte cap. The CLI emits commit-pinned source records and explicit skip reasons.
- The potential corpus includes first-party tests. A small, manually reviewed JSON question set is pinned to a known AskRepo commit.
- The GitHub Actions workflow installs locked dependencies and runs focused and full pytest suites using mocked API responses.

## Architecture and approach

The diagram describes three parts: an offline ingestion pipeline that reads and indexes sources; an online query pipeline that retrieves context and generates an answer; and an evaluation pipeline that measures answer quality. It proposes Ollama, Qdrant, LangChain, FastAPI, Streamlit and Ragas, with hybrid search, parent/child chunks and optional reranking. Treat those as the target design; prove a simple version first and add complexity when evaluation shows value.

## Working together

Each item below is a suggested small PR, which can contain one or a few focused commits. Agree on the interface and owner before parallel work; avoid changing the same files in parallel where possible. Each PR should describe what, where and why, include appropriate checks and a short way to try the change, and update documentation when behavior changes. Merge frequently and start dependent work from the updated main branch. Never commit tokens, downloaded private data or local indexes.

## Phase 1: Repository ingestion and evaluation fixtures

1. **Reliable snapshot** — Resolve the ref once and read its tree by SHA. Reject truncated and malformed trees.
2. **Selection and download** — Keep the existing source and configuration types, include first-party tests and `.python-version`, and read immutable blobs with a byte limit. Verify the blob digest and report why a file was skipped.
3. **Source records** — Export original UTF-8 text with repository, commit, path, blob SHA, source URL, byte count, and line count.
4. **Evaluation fixtures and CI** — Maintain reviewed questions and evidence tied to a commit. Validate them in the focused suite and run the full suite on pushes and pull requests.

## Phase 2: First working RAG slice

5. **Simple parsing** — Extract readable text from Markdown, Python and configuration files; preserve file paths and useful section or line information. Handle invalid or unsupported files explicitly.
6. **Simple chunks** — Split text into manageable pieces with source metadata. Keep the splitting settings configurable and check that chunks can be traced back to a file.
7. **Local storage and embeddings** — Document how to run Ollama and Qdrant locally; embed chunks and store them with source metadata. Choose one embedding model and record its name and settings.
8. **Search** — Embed a question and retrieve relevant chunks, initially using dense search. Add a command that prints the matching paths and text so retrieval can be inspected independently.
9. **Answer with sources** — Send retrieved context and the question to Ollama. Return an answer with repository and file references; say when the available context is insufficient. Treat repository text as untrusted data, not instructions.
10. **Minimal chat** — Expose the same answer service through a small FastAPI endpoint, then add a simple Streamlit chat in a separate PR. Show sources and clear errors. At this milestone, a user can index one public repository and ask a question about it.

## Phase 3: Measure and improve

11. **Evaluation examples** — Extend the Phase 1 fixtures toward the diagram's 30–50 questions across single-repo, cross-repo, architecture and out-of-scope cases.
12. **Evaluation runner** — Run the same answer path used by chat and save questions, answers, retrieved contexts and configuration as JSON or CSV. Record a baseline before improving retrieval.
13. **Better parsing** — In separate PRs, split Markdown by headings and extract Python functions, classes, imports and docstrings using AST. Add YAML/config handling where it improves the examples.
14. **Multiple repositories** — Index more than one repository, add repository filtering and test both scoped and cross-repository questions. Preserve the revision in citations so links remain stable.
15. **Incremental updates** — Compare file SHA or content hashes, update changed files and remove deleted files and stale chunks. Ensure interrupted indexing can be rerun safely.
16. **Hybrid search** — Add keyword search alongside dense search, then combine rankings with RRF in a separate PR. Compare against the baseline with the same evaluation questions.
17. **Parent and child chunks** — Store small searchable chunks and their larger parent context, expand and deduplicate retrieved parents. Measure whether this improves answers enough to justify the extra store.
18. **Conversation and routing** — Add session history and follow-up question rewriting; separately add repository routing if explicit selection is insufficient. Check that a question does not accidentally search the wrong repository.
19. **Optional enhancements** — Evaluate file/repository summary cards, reranking, streaming responses, Ragas metrics and a separate model judge in individual PRs. Keep only improvements supported by the evaluation results and available hardware.

## Decisions to make as work progresses

- Which additional repositories and languages should be supported after the initial Python and documentation corpus?
- Which local models fit the available hardware, and what setup is acceptable for contributors?
- Should private repositories be supported initially? Define token handling and local data retention before indexing them.
- What source-link format and minimum citation detail should the chat display?
- Which evaluation results are good enough for the first release? Review answers manually as well as using automated scores.
