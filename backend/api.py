"""Loopback HTTP interface for the indexed repository chat service."""

import sqlite3
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.answers import AnswerError
from backend.chat import ChatSettings, answer_question, index_summary
from backend.embeddings import EmbeddingError

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Repository = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9-]+/[A-Za-z0-9_.-]+$", max_length=180)
]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: Text


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Text
    repositories: list[Repository] | None = Field(default=None, min_length=1)
    history: list[ChatMessage] = Field(default_factory=list, max_length=8)


def create_app(settings: ChatSettings | None = None) -> FastAPI:
    app = FastAPI(title="AskRepo")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        # Validation errors can include the submitted question or conversation.
        return JSONResponse(status_code=422, content={"detail": "Invalid chat request."})

    @app.get("/health")
    def health() -> dict:
        try:
            return index_summary(settings or ChatSettings.from_env())
        except (OSError, sqlite3.Error, ValueError):
            raise HTTPException(503, "The repository index is unavailable.") from None

    @app.post("/chat")
    def chat(payload: ChatRequest) -> dict:
        try:
            configured = settings or ChatSettings.from_env()
        except (OSError, ValueError):
            raise HTTPException(503, "The chat service configuration is unavailable.") from None

        try:
            result = answer_question(
                payload.question,
                settings=configured,
                repositories=payload.repositories,
                history=[message.model_dump() for message in payload.history],
            )
        except (AnswerError, EmbeddingError):
            raise HTTPException(503, "The local model is unavailable.") from None
        except (OSError, sqlite3.Error):
            raise HTTPException(503, "The repository index is unavailable.") from None
        except ValueError:
            raise HTTPException(400, "The chat request does not match the repository index.") from None
        return asdict(result)

    return app


app = create_app()
