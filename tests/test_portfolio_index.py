"""Protect multi-repository storage, repository scoping, and notebook evidence."""

import json
from dataclasses import replace

import pytest

from backend.chunking import chunk_source
from backend.retrieval import SearchIndex
from backend.sources import SourceRecord, github_source_url


def source(repository, text):
    return SourceRecord(
        "owner", repository, "a" * 40, "README.md", "b" * 40,
        github_source_url("owner", repository, "a" * 40, "README.md"),
        text, "markdown", len(text.encode()), len(text.splitlines()),
    )


def test_portfolio_storage_and_search_keep_repository_scope(tmp_path):
    database = tmp_path / "portfolio.sqlite3"
    records = [source("first", "# Client\nA client\n"), source("second", "# Client\nAnother client\n")]
    with SearchIndex(records) as index:
        index.save(database)
    with SearchIndex.open(database) as reopened:
        assert len(reopened.summary["repositories"]) == 2
        assert reopened.summary["source_count"] == 2
        assert len(reopened.search("client")) == 2
        matches = reopened.search("client", repositories=["owner/second"], limit=1)
        assert len(matches) == 1 and matches[0].source.repository == "second"
        with pytest.raises(ValueError, match="present in the index"):
            reopened.search("client", repositories=["owner/unknown"])


@pytest.mark.parametrize("indent", [None, 2])
def test_notebook_chunks_cite_original_source_and_exclude_outputs(tmp_path, indent):
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["print('hello')\n"], "outputs": [{"text": ["output noise"]}]},
            {"cell_type": "markdown", "source": ["# Explanation\n"]},
        ],
        "nbformat": 4,
    }
    text = json.dumps(notebook, indent=indent) + "\n"
    record = replace(
        source("notebook", text), path="analysis.ipynb", language="jupyter",
        source_url=github_source_url("owner", "notebook", "a" * 40, "analysis.ipynb"),
    )
    chunks = chunk_source(record)
    assert len(chunks) == 2
    assert "hello" in chunks[0].content
    assert all("output noise" not in chunk.content for chunk in chunks)
    lines = text.splitlines(keepends=True)
    for chunk in chunks:
        assert chunk.content in "".join(lines[chunk.start_line - 1:chunk.end_line])
    with SearchIndex([record]) as index:
        index.save(tmp_path / "notebook.sqlite3")
    with SearchIndex.open(tmp_path / "notebook.sqlite3") as index:
        assert index.search("hello")[0].content == chunks[0].content
