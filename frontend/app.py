"""Streamlit chat for the local AskRepo API."""

import os
import re
from urllib.parse import urlsplit

import httpx
import streamlit as st

API_URL = os.environ.get("ASKREPO_API_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 4


def render_answer(response: dict) -> None:
    st.text(response["answer"])
    for citation in response["citations"]:
        start = citation["start_line"]
        end = citation["end_line"]
        lines = str(start) if start == end else f"{start}–{end}"
        path = re.sub(r"([\\`*_[\]~!<>])", r"\\\1", citation["path"])
        with st.expander(f'{citation["repository"]} · {path}:{lines}'):
            st.code(citation["quote"], language=None)
            source_url = citation["source_url"]
            parts = urlsplit(source_url)
            if parts.scheme == "https" and parts.netloc == "github.com":
                st.link_button("View source at this commit", source_url)


def chat_error(error: httpx.HTTPError) -> str:
    if isinstance(error, httpx.TimeoutException):
        return "The chat request timed out. Ask again when the local model is ready."
    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code == 503:
            return "The local model or repository index is unavailable."
        if error.response.status_code in {400, 422}:
            return "The API could not use this question or repository selection."
    return "Could not reach the AskRepo API."


def main() -> None:
    st.set_page_config(page_title="AskRepo", layout="centered")
    st.title("AskRepo")
    endpoint = urlsplit(API_URL)
    if (
        endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"127.0.0.1", "::1"}
        or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
        or endpoint.path not in {"", "/"}
    ):
        st.error("Configure a loopback AskRepo API URL, such as http://127.0.0.1:8000.")
        return

    try:
        health = httpx.get(f"{API_URL}/health", timeout=5.0, trust_env=False)
        health.raise_for_status()
        repositories = health.json()["repositories"]
    except (httpx.HTTPError, ValueError, KeyError) as error:
        if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 503:
            st.error("The repository index is unavailable. Check the index and API configuration.")
        else:
            st.error("Could not read the repository index from the AskRepo API.")
        st.button("Retry")
        return

    if not repositories:
        st.info("Index a GitHub profile to start asking questions.")
        st.button("Refresh index")
        return

    st.caption(f"{len(repositories)} repositories, {health['source_count']} source files indexed")
    names = [entry["repository"] for entry in repositories]
    with st.sidebar:
        selected = st.multiselect("Repositories", names, default=names)
        with st.expander("Indexed revisions"):
            for entry in repositories:
                st.text(f'{entry["repository"]}\n{entry["commit_sha"]}')
        clear_chat = st.button("Clear chat")

    scope = tuple(
        (entry["repository"], entry["commit_sha"])
        for entry in repositories
        if entry["repository"] in selected
    )
    if clear_chat or st.session_state.get("chat_scope") != scope:
        st.session_state.chat_scope = scope
        st.session_state.messages = []
    messages = st.session_state.messages

    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                render_answer(message["response"])

    if not selected:
        st.info("Select at least one repository.")

    question = st.chat_input(
        "Ask about the selected repositories",
        max_chars=MAX_MESSAGE_CHARS,
        disabled=not selected,
    )
    if not question or not question.strip():
        return

    question = question.strip()
    history = [
        {"role": message["role"], "content": message["content"][:MAX_MESSAGE_CHARS]}
        for message in messages[-MAX_HISTORY_MESSAGES:]
    ]
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the selected repositories and generating an answer…"):
                result = httpx.post(
                    f"{API_URL}/chat",
                    json={"question": question, "repositories": selected, "history": history},
                    timeout=httpx.Timeout(180.0, connect=5.0),
                    trust_env=False,
                )
                result.raise_for_status()
                response = result.json()
        except httpx.HTTPError as error:
            st.error(chat_error(error))
            return
        except ValueError:
            st.error("The AskRepo API returned an unreadable answer.")
            return
        render_answer(response)

    messages.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response["answer"], "response": response},
        ]
    )


if __name__ == "__main__":
    main()
