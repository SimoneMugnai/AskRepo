import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import api
from backend.answers import AnswerError, AnswerResult, Citation
from backend.embeddings import EmbeddingError


@pytest.fixture
def client():
    settings = Mock(spec=api.ChatSettings)
    with TestClient(api.create_app(settings)) as test_client:
        yield test_client, settings


def test_health_returns_indexed_revisions(client, monkeypatch):
    test_client, settings = client
    summary = {
        "repositories": [{"repository": "alice/demo", "commit_sha": "abc", "source_count": 1}],
        "source_count": 1,
        "chunk_count": 3,
    }
    summarize = Mock(return_value=summary)
    monkeypatch.setattr(api, "index_summary", summarize)

    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json() == summary
    summarize.assert_called_once_with(settings)


def test_chat_passes_scope_and_history_and_returns_citations(client, monkeypatch):
    test_client, settings = client
    revision = "a" * 40
    source_url = f"https://github.com/alice/demo/blob/{revision}/README.md#L7-L7"
    citation = Citation(1, "alice/demo", revision, "README.md", 7, 7, source_url, "Run demo.")
    answer = Mock(return_value=AnswerResult("Run the demo command.", False, (citation,)))
    monkeypatch.setattr(api, "answer_question", answer)
    history = [{"role": "user", "content": "What does this repo do?"}]

    response = test_client.post(
        "/chat",
        json={"question": " How do I run it? ", "repositories": ["alice/demo"], "history": history},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Run the demo command.",
        "abstained": False,
        "citations": [
            {
                "source_id": 1,
                "repository": "alice/demo",
                "commit_sha": revision,
                "path": "README.md",
                "start_line": 7,
                "end_line": 7,
                "source_url": source_url,
                "quote": "Run demo.",
            }
        ],
    }
    answer.assert_called_once_with(
        "How do I run it?", settings=settings, repositories=["alice/demo"], history=history
    )


def test_chat_defaults_to_all_repositories_and_preserves_abstention(client, monkeypatch):
    test_client, settings = client
    answer = Mock(return_value=AnswerResult("Insufficient evidence.", True, ()))
    monkeypatch.setattr(api, "answer_question", answer)

    response = test_client.post("/chat", json={"question": "hello"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Insufficient evidence.",
        "abstained": True,
        "citations": [],
    }
    answer.assert_called_once_with("hello", settings=settings, repositories=None, history=[])


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "q" * 2001},
        {"question": "hello", "repositories": []},
        {"question": "hello", "repositories": ["../private"]},
        {"question": "hello", "history": [{"role": "system", "content": "private text"}]},
        {"question": "hello", "history": [{"role": "user", "content": "hi"}] * 9},
    ],
)
def test_chat_rejects_malformed_requests(client, monkeypatch, payload):
    test_client, _ = client
    answer = Mock()
    monkeypatch.setattr(api, "answer_question", answer)

    response = test_client.post("/chat", json=payload)

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid chat request."}
    answer.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "status"),
    [(AnswerError, 503), (EmbeddingError, 503), (OSError, 503), (sqlite3.Error, 503), (ValueError, 400)],
)
def test_chat_sanitizes_service_errors(client, monkeypatch, failure, status):
    test_client, _ = client
    answer = Mock(side_effect=failure("private service information"))
    monkeypatch.setattr(api, "answer_question", answer)

    response = test_client.post("/chat", json={"question": "hello"})

    assert response.status_code == status
    assert "private service information" not in response.text


def test_health_sanitizes_index_errors(client, monkeypatch):
    test_client, _ = client
    summarize = Mock(side_effect=sqlite3.Error("private path"))
    monkeypatch.setattr(api, "index_summary", summarize)

    response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "The repository index is unavailable."}
