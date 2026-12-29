"""Answer questions about selected repositories in a saved portfolio index."""

import argparse
import json
import os
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from backend.answers import DEFAULT_CHAT_MODEL, DEFAULT_CHAT_URL, AnswerResult, Citation, LocalChatModel, runtime_value_refusal
from backend.chunking import SourceChunk
from backend.code_facts import contradicts_handler_claim, exception_context, metadata_answer
from backend.embeddings import DEFAULT_EMBEDDING_URL, DEFAULT_MODEL, LocalEmbedder
from backend.retrieval import SEARCH_MODES, SearchIndex
from backend.query_planning import comparison_questions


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


def _context_with_dependencies(
    index: SearchIndex, chunks: list[SourceChunk], question: str,
) -> tuple[list[SourceChunk], tuple[SourceChunk, ...]]:
    primary = _answer_context(chunks)
    if not primary:
        return [], ()
    if re.search(r"\b(stages|steps|phases|workflow|sequence)\b", question, re.I):
        source = primary[0].source
        if source.language == "markdown":
            passages, start, block = [], 1, []
            for number, line in enumerate([*source.content.splitlines(keepends=True), "\n"], 1):
                if line.strip():
                    if not block:
                        start = number
                    block.append(line)
                elif block:
                    text = "".join(block)
                    if len(text) <= 6000 and all(re.search(
                        rf"\b{ordinal} (?:stage|step|phase)\b", text, re.I
                    ) for ordinal in ("first", "second")):
                        passages.append(SourceChunk(source, start, number - 1, text, ""))
                    block = []
            if len(passages) == 1:
                return passages, ()
    # Keep the caller first and class spans narrow so dependencies cannot displace it.
    related = index.related_chunks(chunks[:3])
    coupled = re.search(
        r"\bmetadata\b.*\breturn\b|\breturns?\b.*\b(structure|defined)\b"
        r"|\bentry[ -]?point\b.*\b(do|does|behavior)\b", question, re.I,
    )
    symbols = set(re.findall(r"[A-Za-z_]\w*", question))
    direct = [item for item in index.related_chunks(chunks[:1], symbols=symbols) if item.source != primary[0].source]
    if coupled and len(direct) == 1:
        pair = [primary[0], direct[0]]
        return pair, tuple(pair)
    ordered = [primary[0], *related, *primary[1:]]
    selected = []
    for candidate in ordered:
        if not any(
            previous.source == candidate.source
            and previous.start_line <= candidate.start_line <= candidate.end_line <= previous.end_line
            for previous in selected
        ):
            selected.append(candidate)
    return selected, ()


def _behavior_sources(question: str, chunks: list[SourceChunk]) -> list[SourceChunk]:
    """A dependency declaration alone cannot identify implemented project behavior."""
    if not chunks or not re.search(r"\bwhich (?:project|repository|repo)\b", question, re.I):
        return chunks
    primary = chunks[0].source
    if primary.language not in {"toml", "yaml", "json"}:
        return chunks
    def words(text):
        return {word.rstrip("s") for word in re.findall(r"\w+", text.casefold()) if len(word) > 2}
    terms = words(question) - {"which", "project", "repository", "repo", "the", "and", "use", "for", "doe"}
    def score(source):
        return len(terms & words(source.content))
    candidates = [chunk for chunk in chunks if (
        chunk.source.owner, chunk.source.repository, chunk.source.commit_sha
    ) == (primary.owner, primary.repository, primary.commit_sha)
        and chunk.source.language in {"python", "rust", "r", "markdown"}
        and len(chunk.source.content) <= 6000]
    if candidates:
        best = max(candidates, key=lambda chunk: score(chunk.source))
        if score(best.source) >= 2 and score(best.source) > score(primary):
            return [best, *chunks]
    return chunks


def _comparison_answer(
    model: LocalChatModel, question: str,
    groups: dict[str, tuple[list[SourceChunk], tuple[SourceChunk, ...]]],
) -> AnswerResult:
    """Keep project evidence isolated and join supported answers without synthesis."""
    parts, citations = [], []
    questions = comparison_questions(question, list(groups))
    if questions is None:
        return AnswerResult(
            "I could not safely split this comparison. Ask one specific question per repository, "
            "or use 'How do A and B ...?' with the selected project names.", True, (),
        )
    for repository, (chunks, required) in groups.items():
        scoped_question = (
            f"Answer for {repository} only. {questions[repository]}\n"
            "Answer this specific question; do not add an unrelated project overview. "
            "Do not discuss other repositories or claim efficiency without measured evidence. "
            "If the requested facts are not established, abstain."
        )
        if re.search(r"\b(configure|configuration|credentials|authenticate)\b", question, re.I):
            scoped_question += " Include literal environment/header names, how credentials are passed, and explicit missing-setting behavior."
        if re.search(r"\bprint\b", question, re.I):
            scoped_question += " Cover every normal output statement, including any final count and the output formatting."
        if re.search(r"\bgraphs?\b", question, re.I):
            scoped_question += " State what graph nodes and relationships represent and how this supports its purpose."
        notes, handler_free = exception_context(scoped_question, chunks)
        scoped_question += notes
        if handler_free and not required:
            required = tuple(chunk for chunk in chunks if chunk.source.path in handler_free)
        result = model.answer(scoped_question, chunks, **({"required_sources": required} if required else {}))
        if (
            result.abstained or not result.citations
            or contradicts_handler_claim(result.answer, handler_free)
            or any(cite.repository != repository for cite in result.citations)
            or any(re.search(
                r"(?<![\w-])" + re.escape(other.split("/", 1)[1]) + r"(?![\w-])", result.answer, re.I,
            ) for other in groups if other != repository)
        ):
            return AnswerResult(
                "The available evidence does not establish an answer for every requested repository.",
                True, (),
            )
        parts.append(f"{repository}:\n{result.answer}")
        offset = len(citations)
        citations.extend(
            replace(cite, source_id=offset + number)
            for number, cite in enumerate(result.citations, start=1)
        )
    return AnswerResult("\n\n".join(parts), False, tuple(citations))


def answer_question(
    question: str, *, settings: ChatSettings, repositories: list[str] | None = None,
    history: list[dict] | None = None,
) -> AnswerResult:
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise ValueError("Enter a question of 1 to 2000 characters.")
    if settings.mode not in SEARCH_MODES:
        raise ValueError("Choose bm25, dense, or hybrid search.")
    comparison = bool(re.search(
        r"\b(compare|comparison|different|differences|versus|vs)\b", question, re.I
    ))
    project_comparison = comparison and bool(re.search(r"\b(projects|repos|repositories)\b", question, re.I))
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
    if refusal := runtime_value_refusal(model_question):
        return refusal
    embedding = (
        nullcontext() if settings.mode == "bm25"
        else LocalEmbedder(model=settings.embedding_model, base_url=settings.embedding_url)
    )
    with embedding as embedder, SearchIndex.open(settings.index_path, embedder=embedder) as index:
        available = {item["repository"] for item in index.summary["repositories"]}
        if repositories is not None and (not repositories or not set(repositories) <= available):
            raise ValueError("Select repositories present in the index.")
        permitted = sorted(repositories or available)
        requested = [name for name in sorted(available) if re.search(
            r"(?<![\w-])" + re.escape(name.split("/", 1)[1]) + r"(?![\w-])", question, re.I
        )]
        if not set(requested) <= set(permitted):
            return AnswerResult("Select every repository named in the question before asking about it.", True, ())
        mentioned = requested
        if len(mentioned) == 1 and re.match(r"\s*(how do|compare how|what does each of the)\b", question, re.I):
            name = re.escape(mentioned[0].split("/", 1)[1])
            plain = question.replace("`", "")
            if re.search(rf"\b{name}\s+and\b|\band\s+(?:[\w-]+/)?{name}\b", plain, re.I):
                return AnswerResult("I could not identify every project in this comparison. Name indexed repositories or ask separate questions.", True, ())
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
        separate = len(mentioned) > 1 or (
            project_comparison and not mentioned and scope is not None and len(scope) > 1
        )
        groups = {}
        if separate:
            if len(scope) > 3:
                return AnswerResult("Select up to three repositories for a detailed comparison.", True, ())
            for repository in sorted(scope):
                ranked = index.search(search_query, mode=settings.mode, limit=6, repositories=[repository])
                context = [*index.overview_chunks([repository]), *ranked]
                groups[repository] = _context_with_dependencies(index, context, question)
        chunks = [] if separate else index.search(
            search_query, mode=settings.mode, limit=10, repositories=scope
        )
        overview = not mentioned and overview_question
        if overview and not separate:
            balanced = index.overview_chunks(permitted)
            unique = {chunk.source_url: chunk for chunk in [*balanced, *chunks]}
            chunks = list(unique.values())[:max(10, len(balanced))]
        if not separate:
            chunks, required = _context_with_dependencies(index, _behavior_sources(question, chunks), question)
    if not groups and (fact := metadata_answer(question, tuple(chunks))) is not None:
        return fact
    if not groups:
        notes, handler_free = exception_context(question, chunks)
        model_question += notes
        if handler_free and not required:
            required = tuple(chunk for chunk in chunks if chunk.source.path in handler_free)
        if re.search(r"\btests?\b", question, re.I) and re.search(r"\b(verify|check|assert)\b", question, re.I):
            model_question += "\nDescribe the mock or injection setup and the actual assertions, not just the general test purpose. When the question connects the test to a CLI or caller, explain that connection using both files."
        if re.search(r"\bscale\b", question, re.I) and any(chunk.source.language == "rust" for chunk in chunks):
            model_question += "\nExplain each stored numeric component separately, identify which component is multiplied by the scale, and state the numeric conversions shown in code."
    with LocalChatModel(model=settings.chat_model, base_url=settings.chat_url) as model:
        if groups:
            return _comparison_answer(model, question, groups)
        result = model.answer(model_question, chunks, **({"required_sources": required} if required else {}))
    if contradicts_handler_claim(result.answer, handler_free):
        return AnswerResult("The indexed caller does not establish the exception handler described by the model.", True, ())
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
