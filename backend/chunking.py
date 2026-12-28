"""Split repository text into bounded, citable source chunks."""

import ast
import json
import re
from dataclasses import dataclass, replace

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
    if source.language == "jupyter":
        return _notebook_chunks(source, max_lines=max_lines, max_chars=max_chars)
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


def _notebook_chunks(source: SourceRecord, *, max_lines: int, max_chars: int) -> list[SourceChunk]:
    """Index cell source JSON with its original lines, leaving outputs out."""
    try:
        notebook = json.loads(source.content)
        cells = notebook["cells"]
        if not isinstance(cells, list):
            raise ValueError
        expected = [cell["source"] for cell in cells if cell.get("cell_type") in {"code", "markdown"}]
    except (ValueError, KeyError, TypeError, AttributeError):
        return []
    decoder = json.JSONDecoder()
    chunks = []
    position = 0
    for cell_source in expected:
        if not cell_source:
            continue
        for marker in re.finditer(r'"source"\s*:\s*', source.content[position:]):
            value_start = position + marker.end()
            try:
                value, value_end = decoder.raw_decode(source.content, value_start)
            except ValueError:
                continue
            if value != cell_source:
                continue
            start = position + marker.start()
            line_start = source.content.rfind("\n", 0, start) + 1
            line_end = source.content.find("\n", value_end)
            line_end = len(source.content) if line_end == -1 else line_end + 1
            # Retain complete source lines when they contain no other notebook fields.
            if (
                not source.content[line_start:start].strip()
                and source.content[value_end:line_end].strip() in {"", ","}
            ):
                start = line_start
                value_end = line_end
            offset = source.content.count("\n", 0, start)
            text = source.content[start:value_end]
            excerpt = replace(source, content=text, language="json")
            for chunk in chunk_source(excerpt, max_lines=max_lines, max_chars=max_chars):
                chunks.append(
                    SourceChunk(
                        source, chunk.start_line + offset, chunk.end_line + offset,
                        chunk.content, "notebook cell",
                    )
                )
            position = value_end
            break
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
