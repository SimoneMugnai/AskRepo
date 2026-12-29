from backend.chunking import chunk_source
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url


def source(path, content, language="python", repository="project", commit="a" * 40):
    return SourceRecord(
        owner="org", repository=repository, commit_sha=commit, path=path, blob_sha="b" * 40,
        source_url=github_source_url("org", repository, commit, path),
        content=content, language=language, size=len(content), line_count=len(content.splitlines()),
    )


def test_related_python_chunks_resolve_annotated_local_import_by_revision():
    caller = source("pkg/client.py", 'from .models import Result as Reply\n\ndef load() -> "list[Reply]":\n    return []\n')
    model = source("pkg/models.py", "class Result:\n" + "    # model field\n" * 50 + "    value: str\n")
    decoys = [
        source("pkg/models.py", "class Result: pass\n", repository="other"),
        source("pkg/models.py", "class Result: pass\n", commit="c" * 40),
        source("elsewhere/models.py", "class Result: pass\n"),
    ]
    with SearchIndex([caller, model, *decoys]) as index:
        chunks = index.related_chunks(chunk_source(caller) * 2)
    assert len(chunks) == 1
    result = chunks[0]
    assert result.source == model
    assert result.content == model.content
    assert (result.start_line, result.end_line) == (1, 52)


def test_related_cargo_chunks_find_declared_entrypoint_in_both_directions():
    cargo = source("tools/Cargo.toml", '[[bin]]\nname = "run"\npath = "runner/start.rs"\n', "toml")
    entry = source("tools/runner/start.rs", "// Preamble\n" * 45 + "fn main() {}\n", "rust")
    same_path = source("tools/runner/start.rs", "fn main() {}\n", "rust", repository="other")
    with SearchIndex([cargo, entry, same_path]) as index:
        forward = index.related_chunks(chunk_source(cargo), limit=1)
        reverse = index.related_chunks(chunk_source(entry)[-1:], limit=1)
        assert index.related_chunks(chunk_source(same_path)) == []
    assert len(forward) == len(reverse) == 1
    assert forward[0].source == entry
    assert "fn main()" in forward[0].content
    assert reverse[0].source == cargo
    assert 'path = "runner/start.rs"' in reverse[0].content


def test_related_python_chunks_promote_existing_definition_and_enforce_bounds():
    caller = source(
        "pkg/client.py",
        "from .models import Result, Oversized\n\ndef load() -> tuple[Result, Oversized]:\n    return ()\n",
    )
    model = source(
        "pkg/models.py",
        "class Result:\n    value: str\nclass Oversized:\n    # " + "x" * 6000 + "\n    pass\n",
    )
    selected = [*chunk_source(caller), *chunk_source(model)]
    with SearchIndex([caller, model]) as index:
        assert index.related_chunks(selected, limit=0) == []
        related = index.related_chunks(selected)

    assert len(related) == 1
    assert related[0].symbol == "Result"
    assert any(
        chunk.source == model and chunk.start_line == related[0].start_line
        and chunk.end_line == related[0].end_line
        for chunk in selected
    )


def test_related_python_chunks_ignore_relative_import_above_top_level():
    caller = source("pkg/client.py", "from ..models import Result\n\ndef load() -> Result:\n    pass\n")
    root_model = source("models.py", "class Result: pass\n")
    with SearchIndex([caller, root_model]) as index:
        assert index.related_chunks(chunk_source(caller)) == []
