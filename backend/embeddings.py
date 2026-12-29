"""Generate retrieval embeddings through a local OpenAI-compatible server."""

import math
from collections.abc import Sequence

import httpx

DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_EMBEDDING_URL = "http://127.0.0.1:11434"
_BATCH_SIZE = 8


class EmbeddingError(RuntimeError):
    """The local service could not produce usable embeddings."""


class LocalEmbedder:
    """Encode documents and queries with the Nomic retrieval prefixes."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_EMBEDDING_URL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise EmbeddingError("Invalid local embedding URL.") from None
        if (
            url.scheme not in {"http", "https"}
            or url.host not in {"127.0.0.1", "::1"}
            or url.userinfo
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise EmbeddingError("Use a loopback embedding server URL such as http://127.0.0.1:11434.")
        if not model.strip() or model.strip().casefold().endswith(("-cloud", ":cloud")):
            raise EmbeddingError("Specify a local embedding model.")
        self.model = model
        self._dimension: int | None = None
        self._client = httpx.Client(
            base_url=url, trust_env=False, follow_redirects=False, timeout=120, transport=transport
        )

    def __enter__(self) -> "LocalEmbedder":
        return self

    def __exit__(self, *exc: object) -> None:
        self._client.close()

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Embed document texts in input order."""
        vectors = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            vectors.extend(self._embed([f"search_document: {text}" for text in batch]))
        return vectors

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed one retrieval query with the same model as the documents."""
        return self._embed([f"search_query: {text}"])[0]

    def _embed(self, inputs: list[str]) -> list[tuple[float, ...]]:
        try:
            response = self._client.post(
                "/v1/embeddings",
                json={"model": self.model, "input": inputs, "encoding_format": "float"},
            )
        except httpx.HTTPError:
            raise EmbeddingError("Could not reach the local embedding server.") from None
        if not response.is_success:
            raise EmbeddingError(
                f"Local embedding server returned HTTP {response.status_code}. "
                "Check that the requested model is available locally."
            )
        try:
            payload = response.json()
            data = payload["data"]
            if not isinstance(data, list) or len(data) != len(inputs):
                raise ValueError
            vectors = {}
            for row in data:
                index = row["index"]
                if type(index) is not int or not 0 <= index < len(inputs) or index in vectors:
                    raise ValueError
                vectors[index] = _unit_vector(row["embedding"])
            dimension = self._dimension or len(vectors[0])
            if any(len(vector) != dimension for vector in vectors.values()):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise EmbeddingError("Local embedding server returned invalid vectors.") from None
        self._dimension = dimension
        return [vectors[index] for index in range(len(inputs))]


def _unit_vector(values: object) -> tuple[float, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError
    if not all(type(value) in {int, float} and math.isfinite(value) for value in values):
        raise ValueError
    scale = max(map(abs, values))
    if not scale:
        raise ValueError
    scaled = [value / scale for value in values]
    length = math.hypot(*scaled)
    return tuple(value / length for value in scaled)
