"""Answer questions about selected repositories in a saved portfolio index."""

import argparse
import json
import os
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from backend.answers import DEFAULT_CHAT_MODEL, DEFAULT_CHAT_URL, AnswerResult, Citation, LocalChatModel
from backend.chunking import SourceChunk
from backend.embeddings import DEFAULT_EMBEDDING_URL, DEFAULT_MODEL, LocalEmbedder
from backend.retrieval import SEARCH_MODES, SearchIndex


@dataclass(frozen=True, slots=True)
class ChatSettings:
    index_path: Path = Path("data/processed/portfolio.sqlite3")
    mode: str = "hybrid"
    embedding_model: str = DEFAULT_MODEL
    embedding_url: str = DEFAULT_EMBEDDING_URL
    chat_model: str = DEFAULT_CHAT_MODEL
    chat_url: str = DEFAULT_CHAT_URL

    @classmethod
    def from_env(cls):
        return cls(
            index_path=Path(os.getenv("ASKREPO_INDEX", "data/processed/portfolio.sqlite3")),
            mode=os.getenv("ASKREPO_SEARCH_MODE", "hybrid"),
            embedding_model=os.getenv("ASKREPO_EMBEDDING_MODEL", DEFAULT_MODEL),
            embedding_url=os.getenv("ASKREPO_EMBEDDING_URL", DEFAULT_EMBEDDING_URL),
            chat_model=os.getenv("ASKREPO_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            chat_url=os.getenv("ASKREPO_CHAT_URL", DEFAULT_CHAT_URL),
        )


def index_summary(settings: ChatSettings) -> dict:
    with SearchIndex.open(settings.index_path) as index:
        return {
            **index.summary,
            "search_mode": settings.mode,
            "chat_model": settings.chat_model,
            "embedding_model": settings.embedding_model,
        }


def _answer_context(chunks: list[SourceChunk]) -> list[SourceChunk]:
    """Keep complete small source files together, including adjacent definitions."""
    unique = {}
    for chunk in chunks:
        source = chunk.source
        if source.language != "jupyter" and len(source.content) <= 6000:
            chunk = SourceChunk(source, 1, source.line_count, source.content, "")
        unique.setdefault(chunk.source_url, chunk)
    return list(unique.values())


def answer_question(
    question: str, *, settings: ChatSettings, repositories: list[str] | None = None,
    history: list[dict] | None = None,
) -> AnswerResult:
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise ValueError("Enter a question of 1 to 2000 characters.")
    if settings.mode not in SEARCH_MODES:
        raise ValueError("Choose bm25, dense, or hybrid search.")
    comparison = bool(re.search(
        r"\b(compare|comparison|different|differences|versus|vs|both)\b", question, re.I
    ))
    recent = (history or [])[-4:]
    if any(
        not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"}
        or not isinstance(turn.get("content"), str) or len(turn["content"]) > 2000
        for turn in recent
    ):
        raise ValueError("Conversation history is invalid.")
    overview_question = bool(re.search(r"\b(portfolio|repositories|projects)\b", question, re.I))
    follow_up = not overview_question and (
        bool(re.search(r"\b(it|its|this|that|these|those|they|their)\b", question, re.I))
        or question.casefold().startswith(("what about ", "how about ", "and "))
    )
    if not follow_up:
        recent = []
    previous_questions = [turn["content"] for turn in recent if turn["role"] == "user"]
    search_query = "\n".join([*previous_questions[-2:], question])
    model_question = question
    if recent:
        model_question = (
            f"Previous conversation (context only): {json.dumps(recent)}\n"
            f"Current question: {question}"
        )
    embedding = (
        nullcontext() if settings.mode == "bm25"
        else LocalEmbedder(model=settings.embedding_model, base_url=settings.embedding_url)
    )
    with embedding as embedder, SearchIndex.open(settings.index_path, embedder=embedder) as index:
        available = {item["repository"] for item in index.summary["repositories"]}
        if repositories is not None and (not repositories or not set(repositories) <= available):
            raise ValueError("Select repositories present in the index.")
        permitted = sorted(repositories or available)
        mentioned = [
            name for name in permitted if name.split("/", 1)[1].casefold() in question.casefold()
        ]
        if not mentioned and follow_up:
            mentioned = [
                name for name in permitted
                if name.split("/", 1)[1].casefold() in search_query.casefold()
            ]
        scope = mentioned or repositories
        definition = re.fullmatch(
            r"(?:In [A-Za-z0-9_./-]+,\s*)?"
            r"(?:where is\s+([A-Za-z_]\w*)\s+defined"
            r"|which (?:file|module) defines\s+([A-Za-z_]\w*))[?.\s]*",
            question.replace(chr(96), "").strip(), re.I,
        )
        if definition:
            symbol = definition.group(1) or definition.group(2)
            matches = index.definitions(symbol, scope or permitted)
            if matches:
                citations = tuple(
                    Citation(
                        number, f"{chunk.source.owner}/{chunk.source.repository}",
                        chunk.source.commit_sha, chunk.source.path,
                        chunk.start_line, chunk.end_line, chunk.source_url, chunk.content,
                    )
                    for number, chunk in enumerate(matches, start=1)
                )
                locations = ", ".join(f"{cite.repository}/{cite.path}" for cite in citations)
                return AnswerResult(f"{symbol} is defined in {locations}.", False, citations)
        chunks = index.search(
            search_query, mode=settings.mode, limit=10, repositories=scope
        )
        overview = not mentioned and overview_question
        if overview:
            balanced = index.overview_chunks(permitted)
            unique = {chunk.source_url: chunk for chunk in [*balanced, *chunks]}
            chunks = list(unique.values())[:max(10, len(balanced))]
        elif (
            scope is not None and 1 < len(scope) <= 3
            and (comparison or len(mentioned) > 1)
        ):
            # Keep each selected project represented when a question compares a few repositories.
            scoped = [
                index.search(search_query, mode=settings.mode, limit=2, repositories=[name])
                for name in scope
            ]
            balanced = [
                group[rank] for rank in range(2) for group in scoped if rank < len(group)
            ]
            balanced = [*index.overview_chunks(scope), *balanced]
            unique = {}
            for chunk in [*balanced, *chunks]:
                unique.setdefault(chunk.source_url, chunk)
            chunks = list(unique.values())[:10]
    chunks = _answer_context(chunks)
    with LocalChatModel(model=settings.chat_model, base_url=settings.chat_url) as model:
        result = model.answer(model_question, chunks)
    required = set()
    if len(mentioned) > 1:
        required = set(mentioned)
    elif comparison:
        required = set(scope or [])
    if not result.abstained and required and not required <= {cite.repository for cite in result.citations}:
        return AnswerResult(
            "The available evidence does not establish an answer for every requested repository.",
            True, (),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--repository", action="append")
    args = parser.parse_args()
    settings = ChatSettings.from_env()
    if args.index is not None:
        settings = ChatSettings(**{**asdict(settings), "index_path": args.index})
    try:
        result = answer_question(args.question, settings=settings, repositories=args.repository)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
