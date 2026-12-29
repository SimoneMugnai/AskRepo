"""Check the evidence delivered to chat without running a language model."""

from dataclasses import replace

from backend import chat
from backend.answers import AnswerResult
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url


def answer_context(tmp_path, monkeypatch, files, question, response="Test response"):
    records = [SourceRecord(
        "org", "project", "a" * 40, path, "b" * 40,
        github_source_url("org", "project", "a" * 40, path),
        text, language, len(text.encode()), len(text.splitlines()),
    ) for path, text, language in files]
    database = tmp_path / "context.sqlite3"
    with SearchIndex(records) as index:
        index.save(database)
    observed = {}

    class Model:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def answer(self, question, chunks, **options):
            observed.update(question=question, chunks=chunks, options=options)
            return AnswerResult(response, False, ())

    monkeypatch.setattr(chat, "LocalChatModel", Model)
    observed["result"] = chat.answer_question(question, settings=replace(chat.ChatSettings(), index_path=database, mode="bm25"))
    return observed


def test_ordered_workflow_uses_explicit_operations_with_original_lines(tmp_path, monkeypatch):
    paragraph = "In the first stage, clean the input. In the second stage, forecast from clean input.\n"
    text = "# Pipeline\n\n1. Cleaning\n2. A two-stage forecasting approach\n\n" + paragraph
    result = answer_context(tmp_path, monkeypatch, [("README.md", text, "markdown")],
                            "What are the two stages in the pipeline?")
    assert len(result["chunks"]) == 1
    excerpt = result["chunks"][0]
    assert excerpt.content == paragraph
    assert (excerpt.start_line, excerpt.end_line) == (6, 6)
    assert excerpt.source_url.endswith("#L6")


def test_project_behavior_prefers_implementation_over_dependency_manifest(tmp_path, monkeypatch):
    files = [
        ("pyproject.toml", 'description = "project uses neo4j folders files"\n', "toml"),
        ("main.py", '"""Store filesystem folders and files in Neo4j."""\nfrom neo4j import GraphDatabase\n', "python"),
    ]
    result = answer_context(tmp_path, monkeypatch, files,
                            "Which project uses Neo4j to represent filesystem folders and files?")
    assert result["chunks"][0].source.path == "main.py"


def test_ambiguous_return_models_do_not_force_an_arbitrary_pair(tmp_path, monkeypatch):
    files = [
        ("client.py", "from models import First, Second\ndef fetch() -> tuple[First, Second]:\n    return ()\n", "python"),
        ("models.py", "class First: pass\nclass Second: pass\n", "python"),
    ]
    result = answer_context(tmp_path, monkeypatch, files, "What metadata does fetch return?")
    assert not result["options"]
    assert {chunk.source.path for chunk in result["chunks"]} == {"client.py", "models.py"}


def test_neighboring_method_cannot_supply_a_required_return_type(tmp_path, monkeypatch):
    files = [
        ("client.py", "from models import Other\nclass Client:\n"
         "    def fetch(self) -> dict:\n        return {}\n"
         "    def unrelated(self) -> Other:\n        return Other()\n", "python"),
        ("models.py", "class Other: pass\n", "python"),
    ]
    result = answer_context(tmp_path, monkeypatch, files, "What metadata does fetch return?")
    assert not result["options"]


def test_invented_caller_handler_is_withheld_and_caller_evidence_is_required(tmp_path, monkeypatch):
    files = [
        ("main.py", "def main():\n    client.fetch()\n", "python"),
        ("client.py", "def fetch():\n    raise RuntimeError('failure')\n", "python"),
    ]
    observed = answer_context(tmp_path, monkeypatch, files, "What happens after an error in main.py fetch?",
                              "The main.py script catches RuntimeError and prints an error.")
    assert "main contains no explicit try/except" in observed["question"]
    assert {item.source.path for item in observed["options"]["required_sources"]} == {"main.py"}
    assert observed["result"].abstained and not observed["result"].citations
