"""Check that chunks preserve the evidence and its original line numbers."""

from dataclasses import replace

from backend.chunking import chunk_source
from backend.sources import SourceRecord


def _source(content: str, language: str) -> SourceRecord:
    return SourceRecord(
        owner="octocat",
        repository="example",
        commit_sha="a" * 40,
        path="example",
        blob_sha="b" * 40,
        source_url="https://github.com/octocat/example/blob/pinned/example",
        content=content,
        language=language,
        size=len(content.encode()),
        line_count=content.count("\n") + int(bool(content) and not content.endswith("\n")),
    )


def test_python_chunks_preserve_decorators_and_source_lines() -> None:
    source = _source("import x\r\n\r\n@x.wrap\r\nasync def send():\r\n    return x\r\n\r\nclass App:\r\n    pass", "python")

    chunks = chunk_source(source)

    assert "".join(chunk.content for chunk in chunks) == source.content
    assert [(chunk.symbol, chunk.start_line, chunk.end_line) for chunk in chunks] == [
        ("", 1, 2), ("send", 3, 5), ("", 6, 6), ("App", 7, 8),
    ]
    assert chunks[1].source_url == source.source_url + "#L3-L5"
    assert chunks[2].source_url == source.source_url + "#L6"


def test_markdown_fenced_examples_do_not_create_sections() -> None:
    source = _source("# Start\n~~~python\n# example\n~~~\n## Usage ##\nRun it.\n", "markdown")

    chunks = chunk_source(source)

    assert [(chunk.symbol, chunk.start_line) for chunk in chunks] == [("Start", 1), ("Usage", 5)]
    assert "".join(chunk.content for chunk in chunks) == source.content


def test_invalid_python_uses_bounded_fallback_including_long_lines() -> None:
    source = _source("abcdefghij\nz\n!\ninvalid(", "python")

    chunks = chunk_source(source, max_lines=2, max_chars=5)

    assert "".join(chunk.content for chunk in chunks) == source.content
    assert all(len(chunk.content) <= 5 for chunk in chunks)
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 1), (1, 1), (1, 2), (3, 3), (4, 4), (4, 4),
    ]
    assert chunk_source(replace(source, content="", size=0, line_count=0)) == []
