from dataclasses import replace

from backend.chunking import chunk_source
from backend.code_facts import contradicts_handler_claim, exception_context, metadata_answer
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url

QUESTION = "What metadata does Demo fetch return and where is its structure defined?"


def _source(path, text):
    commit = "a" * 40
    return SourceRecord(
        "org", "demo", commit, path, "b" * 40, github_source_url("org", "demo", commit, path),
        text, "python", len(text), len(text.splitlines()),
    )


def test_metadata_answer_preserves_aliased_type_and_every_field():
    caller = _source("pkg/client.py", "from .models import Result as Reply\n\ndef fetch() -> list[Reply]:\n    return []\n")
    model = _source(
        "pkg/models.py",
        "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass Result:\n"
        "    name: str\n    count: int | None\n    mode: str = 'file'\n",
    )
    ranked = chunk_source(caller)
    with SearchIndex([caller, model]) as index:
        definition, = index.related_chunks(ranked)
    result = metadata_answer(QUESTION, (*ranked, definition))
    assert result is not None and not result.abstained
    assert "annotated to return `list[Reply]`" in result.answer
    assert "`name` (`str`), `count` (`int | None`), `mode` (`str`)" in result.answer
    assert [citation.path for citation in result.citations] == ["pkg/client.py", "pkg/models.py"]
    assert metadata_answer("What metadata does fetch and nonexistent_method return?", (*ranked, definition)) is None

    assert metadata_answer(QUESTION, (*ranked, replace(
        definition, source=replace(model, commit_sha="c" * 40)
    ))) is None
    duplicate = _source("pkg/other.py", "def fetch() -> int:\n    return 0\n")
    assert metadata_answer(QUESTION, (*ranked, definition, *chunk_source(duplicate))) is None


def test_metadata_answer_declines_special_fields_and_unlinked_same_name():
    caller = _source("pkg/client.py", "from .models import Result\n\ndef fetch() -> Result:\n    pass\n")
    model_text = (
        "from typing import ClassVar as Shared\nfrom dataclasses import dataclass\n"
        "@dataclass\nclass Result:\n    value: str\n    counter: Shared[int] = 0\n"
    )
    model = _source("pkg/models.py", model_text)
    ranked = chunk_source(caller)
    with SearchIndex([caller, model]) as index:
        definition, = index.related_chunks(ranked)
    assert metadata_answer(QUESTION, (*ranked, definition)) is None

    other = _source("pkg/other.py", "@dataclass\nclass Result:\n    value: str\n")
    assert metadata_answer(QUESTION, (*ranked, *chunk_source(other))) is None


def test_exception_notes_and_guard_distinguish_caller_from_callee_handlers():
    caller = _source("main.py", "def main():\n    client.fetch()\n")
    callee = _source("client.py", "def fetch():\n    raise RuntimeError('failure')\n")
    chunks = [*chunk_source(caller), *chunk_source(callee)]
    notes, paths = exception_context("How does a failed listing reach the CLI?", chunks)
    assert "main.py: main calls client.fetch at line 2" in notes
    assert "no explicit try/except" in notes and paths == {"main.py"}
    assert contradicts_handler_claim("The `main.py` script catches RuntimeError.", paths)
    assert contradicts_handler_claim("The error is caught in main.py.", paths)
    assert contradicts_handler_claim("The CLI then catches the error.", paths)
    assert contradicts_handler_claim("The main() function catches the error.", paths)
    assert not contradicts_handler_claim("The error is not caught in main.py.", paths)
    assert not contradicts_handler_claim("It propagates without being caught by main.py.", paths)
    assert not contradicts_handler_claim("main.py does not catch the error.", paths)
    assert not contradicts_handler_claim("main.py calls fetch, which catches HTTPError.", paths)
    assert exception_context("What metadata is returned?", chunks) == ("", set())


def test_module_handler_cannot_be_ruled_out_by_a_handler_free_main():
    caller = _source("main.py", "def main():\n    client.fetch()\ntry:\n    main()\nexcept Exception:\n    pass\n")
    callee = _source("client.py", "def fetch():\n    pass\n")
    notes, paths = exception_context("What happens after an error?", [*chunk_source(caller), *chunk_source(callee)])
    assert "main contains no explicit try/except" in notes
    assert not paths
    assert not contradicts_handler_claim("main.py catches Exception.", paths)
