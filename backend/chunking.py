"""Split repository text into bounded, citable source chunks."""

import ast
import re
from dataclasses import dataclass

from backend.sources import SourceRecord

_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)\s*$")


@dataclass(frozen=True, slots=True)
class SourceChunk:
    source: SourceRecord
    start_line: int
    end_line: int
    content: str
    symbol: str

    @property
    def source_url(self) -> str:
        fragment = f"#L{self.start_line}"
        if self.start_line != self.end_line:
            fragment += f"-L{self.end_line}"
        return self.source.source_url + fragment


def chunk_source(
    source: SourceRecord, *, max_lines: int = 40, max_chars: int = 4000
) -> list[SourceChunk]:
    """Preserve source text and split at structural boundaries where possible."""
    if max_lines < 1 or max_chars < 1:
        raise ValueError("Chunk limits must be positive.")
    lines = source.content.split("\n")
    if not lines[-1]:
        lines.pop()
    for index in range(len(lines)):
        if index < len(lines) - 1 or source.content.endswith("\n"):
            lines[index] += "\n"

    boundaries = _boundaries(source, lines)
    chunks: list[SourceChunk] = []
    parts: list[str] = []
    symbol = ""
    start = 1
    end = 1
    length = 0
    for number, line in enumerate(lines, start=1):
        if parts and (
            number in boundaries or number - start >= max_lines or length + len(line) > max_chars
        ):
            chunks.append(SourceChunk(source, start, end, "".join(parts), symbol))
            parts = []
            length = 0
        symbol = boundaries.get(number, symbol)
        for offset in range(0, len(line), max_chars):
            if offset:
                chunks.append(SourceChunk(source, start, end, "".join(parts), symbol))
                parts = []
                length = 0
            if not parts:
                start = number
            piece = line[offset : offset + max_chars]
            parts.append(piece)
            end = number
            length += len(piece)
    if parts:
        chunks.append(SourceChunk(source, start, end, "".join(parts), symbol))
    return chunks


def _boundaries(source: SourceRecord, lines: list[str]) -> dict[int, str]:
    if source.language == "python":
        try:
            tree = ast.parse(source.content)
        except (SyntaxError, RecursionError):
            return {}
        boundaries = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = min((decorator.lineno for decorator in node.decorator_list), default=node.lineno)
                boundaries[start] = node.name
                if node.end_lineno is not None:
                    boundaries[node.end_lineno + 1] = ""
        return boundaries
    if source.language == "markdown":
        return _markdown_boundaries(lines)
    return {}


def _markdown_boundaries(lines: list[str]) -> dict[int, str]:
    boundaries = {}
    fence = ""
    for number, line in enumerate(lines, start=1):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        heading = _HEADING.match(line)
        if heading:
            boundaries[number] = re.sub(r"[ \t]+#+$", "", heading[1])
    return boundaries
