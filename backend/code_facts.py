"""Extract narrow, statically verifiable facts from selected Python excerpts."""

import ast
import re
from dataclasses import replace
from pathlib import PurePosixPath

from backend.answers import AnswerResult, Citation
from backend.chunking import SourceChunk
from backend.retrieval import _python_dependencies, _python_tree

_METADATA_QUESTION = re.compile(
    r"what metadata does (?P<subject>[\w.` -]+) return"
    r"(?: and where is (?:its|the) (?:structure|type|model) defined)?\??",
    re.IGNORECASE,
)


def exception_context(question: str, chunks: list[SourceChunk]) -> tuple[str, set[str]]:
    """Annotate syntactic absence of handlers, without inferring dynamic call flow."""
    if not re.search(r"\b(error|errors|exception|exceptions|failed|failure|catch)\b", question, re.I):
        return "", set()
    trees = {}
    for chunk in chunks:
        if chunk.source.language == "python":
            trees.setdefault(chunk.source, _python_tree(chunk.source))
    methods = {
        node.name for tree in trees.values() if tree is not None
        for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    notes, paths = [], set()
    for source, tree in trees.items():
        if tree is None:
            continue
        for function in tree.body:
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or function.name != "main":
                continue
            if any(isinstance(node, (ast.Try, ast.TryStar)) for node in ast.walk(function)):
                continue
            calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr in methods]
            for call in calls[:3]:
                notes.append(
                    f"{source.path}: main calls {ast.unparse(call.func)} at line {call.lineno}; "
                    "main contains no explicit try/except statement."
                )
                if not any(isinstance(node, (ast.Try, ast.TryStar)) for node in ast.walk(tree)):
                    paths.add(source.path)
    if not notes:
        return "", set()
    return "\nVerified static source facts (do not invent handlers):\n" + "\n".join(notes), paths


def contradicts_handler_claim(answer: str, paths: set[str]) -> bool:
    """Reject explicit claims that a verified handler-free caller catches errors."""
    text = answer.replace("`", "")
    for path in paths:
        for name in {path, PurePosixPath(path).name, "main()", "CLI", "caller"}:
            target = re.escape(name)
            matches = re.finditer(
                target + r"\s+(?:(?:script|module|function|then|also|will|itself|explicitly|directly)\s+){0,4}"
                r"(?:catches|catch|handles|handle)\b"
                r"|\b(?:caught|handled)\s+(?:in|by)\s+(?:the\s+)?" + target,
                text, re.I,
            )
            for match in matches:
                before = text[max(0, match.start() - 50):match.start()]
                if not re.search(r"\b(?:not|never|without)(?:\s+\w+)?\s*$|n't\s*$|\bno\s+\w+\s+(?:is|are)\s*$", before, re.I):
                    return True
    return False


def _named(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Name) and node.id == name
        or isinstance(node, ast.Attribute) and node.attr == name
    )


def _field_types(definition: ast.ClassDef, module: ast.Module) -> list[str] | None:
    if definition.bases or definition.keywords or len(definition.decorator_list) != 1:
        return None
    decorator = definition.decorator_list[0]
    if not _named(decorator.func if isinstance(decorator, ast.Call) else decorator, "dataclass"):
        return None
    special_names = {"ClassVar", "InitVar", "KW_ONLY"}
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom):
            special_names.update(
                alias.asname for alias in statement.names
                if alias.name in {"ClassVar", "InitVar", "KW_ONLY"} and alias.asname
            )
    fields = {}
    for node in definition.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Pass)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if not isinstance(node, ast.AnnAssign) or not node.simple or not isinstance(node.target, ast.Name):
            return None
        annotation = node.annotation
        if any(
            any(_named(part, name) for name in special_names)
            or isinstance(part, (ast.Call, ast.Lambda, ast.comprehension))
            for part in ast.walk(annotation)
        ):
            return None
        # A string annotation can hide a special field or an unresolved type alias.
        if isinstance(annotation, ast.Constant) or node.target.id in fields:
            return None
        fields[node.target.id] = ast.unparse(annotation)
    return [f"`{name}` (`{kind}`)" for name, kind in fields.items()]


def metadata_answer(question: str, sources: tuple[SourceChunk, ...]) -> AnswerResult | None:
    """Answer only when a named function and its complete dataclass are in evidence."""
    match = _METADATA_QUESTION.fullmatch(question.strip())
    if not match or re.search(r"\b(and|or)\b", match["subject"], re.I):
        return None
    words = set(re.findall(r"\b\w+\b", question))
    functions = {}
    parsed = {}
    for position, chunk in enumerate(sources, start=1):
        source = chunk.source
        if source.language != "python":
            continue
        if source not in parsed:
            parsed[source] = _python_tree(source)
        tree = parsed[source]
        if tree is None:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in words
                and chunk.start_line <= node.lineno <= chunk.end_line
            ):
                functions.setdefault((source, node.lineno), (position, chunk, node))
    if len(functions) != 1:
        return None
    caller_id, caller, function = next(iter(functions.values()))
    if function.returns is None or function.returns.end_lineno > caller.end_line:
        return None
    source = caller.source
    revision = (source.owner, source.repository, source.commit_sha)
    files = {
        chunk.source.path: chunk.source for chunk in sources
        if (chunk.source.owner, chunk.source.repository, chunk.source.commit_sha) == revision
    }
    try:
        anchor = replace(caller, start_line=function.lineno, end_line=function.lineno)
        links = {
            (item.source, item.start_line, item.end_line): item
            for item in _python_dependencies(anchor, files, {function.name})
        }
        returns = ast.unparse(function.returns)
        if len(links) != 1:
            return None
        linked = next(iter(links.values()))
        for model_id, model in enumerate(sources, start=1):
            if (
                model.source == linked.source
                and model.start_line <= linked.start_line
                and model.end_line >= linked.end_line
            ):
                break
        else:
            return None
        tree = ast.parse(linked.content)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef):
            return None
        module = parsed.get(model.source)
        if module is None:
            return None
        fields = _field_types(tree.body[0], module)
    except (SyntaxError, RecursionError, ValueError):
        return None
    if not fields:
        return None
    citations = tuple(
        Citation(
            position, f"{chunk.source.owner}/{chunk.source.repository}", chunk.source.commit_sha,
            chunk.source.path, chunk.start_line, chunk.end_line, chunk.source_url, chunk.content,
        )
        for position, chunk in dict(((caller_id, caller), (model_id, model))).items()
    )
    return AnswerResult(
        f"`{function.name}` is annotated to return `{returns}`. "
        f"The linked dataclass `{linked.symbol}` in `{model.source.path}` declares "
        + ", ".join(fields) + ".",
        False, citations,
    )
