"""Exercise snapshot resolution against GitHub's REST response shapes."""

import httpx
import pytest

from backend.github.client import GitHubClient
from backend.github.exceptions import GitHubClientError, TruncatedTreeError

COMMIT = "a" * 40
TREE = "b" * 40
BLOB = "c" * 40
REPO = "/repos/octocat/hello-world"


def test_list_files_returns_only_file_entries() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.raw_path == f"{REPO}/commits/release%2Fv1".encode():
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
        assert request.url.path == f"{REPO}/git/trees/{TREE}"
        assert request.url.params["recursive"] == "1"
        return httpx.Response(
            200,
            json={
                "sha": TREE,
                "truncated": False,
                "tree": [
                    {"path": "src", "type": "tree", "mode": "040000", "sha": "d" * 40},
                    {
                        "path": "src/app.py",
                        "type": "blob",
                        "mode": "100644",
                        "sha": BLOB,
                        "size": 42,
                        "url": f"https://api.github.com{REPO}/git/blobs/{BLOB}",
                    },
                ],
            },
        )

    with httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(respond)) as http:
        files = GitHubClient(client=http).list_files("octocat", "hello-world", ref="release/v1")

    assert [(file.path, file.sha, file.size, file.url) for file in files] == [
        ("src/app.py", BLOB, 42, f"https://api.github.com{REPO}/git/blobs/{BLOB}")
    ]


@pytest.mark.parametrize(
    ("payload", "error", "message"),
    [
        ({"truncated": True, "tree": []}, TruncatedTreeError, "truncated"),
        ({"sha": TREE, "tree": []}, GitHubClientError, "malformed tree"),
        ({"sha": TREE, "truncated": False, "tree": [None]}, GitHubClientError, "malformed tree entry"),
        ({"sha": "d" * 40, "truncated": False, "tree": []}, GitHubClientError, "malformed tree"),
    ],
)
def test_incomplete_or_malformed_tree_fails(payload, error, message) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"{REPO}/commits/main":
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
        assert request.url.path == f"{REPO}/git/trees/{TREE}"
        return httpx.Response(200, json=payload)

    with httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(error, match=message):
            GitHubClient(client=http).resolve_snapshot("octocat", "hello-world", "main")


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (200, b"not JSON", "invalid JSON"),
        (200, b'{"sha": "main"}', "malformed commit"),
        (403, b"private provider response", "HTTP 403"),
    ],
)
def test_ref_resolution_errors_are_domain_errors(status, body, message) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(status, content=body))
    with httpx.Client(base_url="https://api.github.com", transport=transport) as http:
        with pytest.raises(GitHubClientError, match=message) as error:
            GitHubClient(client=http).resolve_snapshot("octocat", "hello-world")
    assert "private provider response" not in str(error.value)
