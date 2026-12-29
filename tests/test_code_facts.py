from dataclasses import replace

from backend.chunking import chunk_source
from backend.code_facts import metadata_answer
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
