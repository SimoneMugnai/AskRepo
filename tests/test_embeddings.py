"""Exercise the embedding HTTP contract without a model service."""

import json

import httpx
import pytest

from backend.embeddings import DEFAULT_MODEL, EmbeddingError, LocalEmbedder


def test_embedding_batches_restore_order_and_normalize():
    requests = []

    def respond(request):
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        assert body["model"] == DEFAULT_MODEL
        assert body["encoding_format"] == "float"
        requests.extend(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [0, 2] if text.endswith("second") else [3, 0]}
                    for index, text in reversed(list(enumerate(body["input"])))
                ],
            },
        )

    documents = ["first", "second"] * 9
    with LocalEmbedder(transport=httpx.MockTransport(respond)) as embedder:
        assert embedder.embed_documents(documents) == [(1.0, 0.0), (0.0, 1.0)] * 9
        assert embedder.embed_query("lookup") == (1.0, 0.0)
    assert requests == [*(f"search_document: {text}" for text in documents), "search_query: lookup"]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(307, headers={"Location": "http://example.com"}), "HTTP 307"),
        (httpx.Response(404, text="private source text"), "HTTP 404"),
        (httpx.Response(200, json={"data": []}), "invalid vectors"),
        (httpx.Response(200, json={"data": [{"index": 1, "embedding": [1.0]}]}), "invalid vectors"),
        (httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0]}]}), "invalid vectors"),
    ],
)
def test_unusable_embedding_responses_fail_cleanly(response, message):
    with LocalEmbedder(transport=httpx.MockTransport(lambda request: response)) as embedder:
        with pytest.raises(EmbeddingError, match=message) as error:
            embedder.embed_query("private source text")
    assert "private source text" not in str(error.value)


def test_embedding_endpoint_stays_on_loopback():
    with pytest.raises(EmbeddingError, match="loopback"):
        LocalEmbedder(base_url="http://127.0.0.1.example.com:11434")
