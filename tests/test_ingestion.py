"""Test the public ingestion flow with mocked GitHub HTTP responses."""

import json
from hashlib import sha1

import httpx
import pytest

import main
from backend.github.client import GitHubClient
from backend.github.exceptions import GitHubClientError
from backend.github.filters import MAX_FILE_SIZE
from backend.ingestion import ingest_repository

REPO = "/repos/octocat/example"
COMMIT = "a" * 40
TREE = "b" * 40


def add_blob(entries, blobs, path, data, *, size=None, mode="100644"):
    sha = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    url = f"{REPO}/git/blobs/{sha}"
    entry = {"path": path, "mode": mode, "type": "blob", "sha": sha, "url": f"https://api.github.com{url}"}
    if size is not None:
        entry["size"] = size
    entries.append(entry)
    blobs[url] = data
    return sha


def test_ingestion_is_pinned_deterministic_and_reports_skips(monkeypatch, capsys) -> None:
    entries, blobs = [], {}
    code = "value = 'caf\u00e9'\r\n# Done"
    code_sha = add_blob(entries, blobs, "src/example #1.py", code.encode(), size=1)
    add_blob(entries, blobs, "tests/test_example.py", b"assert True\n")
    add_blob(entries, blobs, "pyproject.toml", b"")
    add_blob(entries, blobs, "bad.py", b"\xff")
    add_blob(entries, blobs, "bad.ipynb", b"{")
    add_blob(entries, blobs, "binary.md", b"\x00binary")
    add_blob(entries, blobs, "big.py", b"a" * (MAX_FILE_SIZE + 1))
    add_blob(entries, blobs, "underreported.py", b"b" * (MAX_FILE_SIZE + 1), size=1)
    add_blob(entries, blobs, "image.png", b"unused image")
    add_blob(entries, blobs, "build/generated.py", b"unused build file")
    add_blob(entries, blobs, "symlink.py", b"src/example.py", mode="120000")
    never_download = {"image.png", "build/generated.py", "symlink.py"}
    blocked_urls = {item["url"] for item in entries if item["path"] in never_download}

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path in {f"{REPO}/commits/main", f"{REPO}/commits/{COMMIT}"}:
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
        if request.url.path == f"{REPO}/git/trees/{TREE}":
            return httpx.Response(200, json={"sha": TREE, "truncated": False, "tree": entries})
        assert str(request.url) not in blocked_urls
        assert request.headers["Accept"] == "application/vnd.github.raw+json"
        return httpx.Response(200, content=blobs[request.url.path])

    with httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(respond)) as http:
        client = GitHubClient(client=http)
        first = ingest_repository(client, "octocat", "example", "main")
        entries.reverse()
        assert ingest_repository(client, "octocat", "example", "main") == first

        monkeypatch.setattr(main, "GitHubClient", lambda: client)
        monkeypatch.setattr("sys.argv", ["main.py", "octocat", "example", "--ref", COMMIT, "--ingest"])
        main.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["snapshot"]["ref"] == COMMIT
    assert payload["snapshot"]["commit_sha"] == COMMIT
    assert first.snapshot.ref == "main"
    assert [source.path for source in first.sources] == [
        "pyproject.toml", "src/example #1.py", "tests/test_example.py"
    ]
    assert [(source.language, source.line_count) for source in first.sources] == [
        ("toml", 0), ("python", 2), ("python", 1)
    ]
    assert all(source.commit_sha == COMMIT for source in first.sources)
    assert payload["sources"][1] == {
        "owner": "octocat",
        "repository": "example",
        "commit_sha": COMMIT,
        "path": "src/example #1.py",
        "blob_sha": code_sha,
        "source_url": f"https://github.com/octocat/example/blob/{COMMIT}/src/example%20%231.py",
        "content": code,
        "language": "python",
        "size": len(code.encode()),
        "line_count": 2,
    }
    assert {item.path: item.reason for item in first.skipped} == {
        "bad.py": "invalid_utf8",
        "bad.ipynb": "invalid_notebook",
        "big.py": "oversized",
        "binary.md": "binary",
        "build/generated.py": "excluded_directory",
        "image.png": "unsupported_type",
        "symlink.py": "symlink",
        "underreported.py": "oversized",
    }


@pytest.mark.parametrize(
    ("status", "message"),
    [(429, "HTTP 429"), (200, "wrong blob")],
)
def test_download_failure_aborts_before_cli_emits_a_snapshot(
    status, message, monkeypatch, capsys
) -> None:
    entries, blobs = [], {}
    add_blob(entries, blobs, "main.py", b"expected content")
    token = "test-token"

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {token}"
        if request.url.path == f"{REPO}/commits/HEAD":
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
        if request.url.path == f"{REPO}/git/trees/{TREE}":
            return httpx.Response(200, json={"sha": TREE, "truncated": False, "tree": entries})
        assert request.url.path in blobs
        return httpx.Response(status, content=token.encode())

    with httpx.Client(
        base_url="https://api.github.com",
        headers={"Authorization": f"Bearer {token}"},
        transport=httpx.MockTransport(respond),
    ) as http:
        client = GitHubClient(client=http)
        with pytest.raises(GitHubClientError, match=message) as error:
            ingest_repository(client, "octocat", "example")
        assert token not in str(error.value)

        monkeypatch.setattr(main, "GitHubClient", lambda: client)
        monkeypatch.setattr("sys.argv", ["main.py", "octocat", "example", "--ingest"])
        with pytest.raises(SystemExit) as exit_info:
            main.main()
        assert exit_info.value.code == 1

    output = capsys.readouterr()
    assert output.out == ""
    assert message in output.err
    assert token not in output.err
