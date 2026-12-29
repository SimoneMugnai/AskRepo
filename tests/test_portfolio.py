"""Verify public profile discovery and pinned repository ingestion."""

from hashlib import sha1

import httpx
import pytest

from backend.github.client import GitHubClient
from backend.github.exceptions import GitHubClientError, TruncatedTreeError
from backend.portfolio import ingest_public_profile

OWNER = "Octocat"
PROFILE_PATH = "/users/Octocat/repos"
COMMIT = "a" * 40
TREE = "b" * 40
CONTENT = b"def hello():\n    return 'hello'\n"
BLOB = sha1(b"blob %d\0" % len(CONTENT) + CONTENT, usedforsecurity=False).hexdigest()


def repository(name: str, *, fork: bool = False, private: bool = False) -> dict:
    return {
        "owner": {"login": OWNER},
        "name": name,
        "default_branch": "release/v1",
        "fork": fork,
        "private": private,
        "size": 1,
    }


def test_public_repository_discovery_follows_all_pages() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == PROFILE_PATH
        assert request.url.params["per_page"] == "100"
        assert request.url.params["type"] == "owner"
        if request.url.params["page"] == "1":
            return httpx.Response(
                200,
                json=[repository("Zebra"), repository("Hidden", private=True)],
                headers={"Link": f'<https://api.github.com{PROFILE_PATH}?page=2>; rel="next"'},
            )
        assert request.url.params["page"] == "2"
        return httpx.Response(200, json=[repository("apple", fork=True), repository("Banana")])

    with httpx.Client(base_url=GitHubClient.base_url, transport=httpx.MockTransport(respond)) as http:
        found = GitHubClient(client=http).list_public_repositories(OWNER)

    assert [(repo.name, repo.fork) for repo in found] == [
        ("apple", True), ("Banana", False), ("Zebra", False)
    ]


@pytest.mark.parametrize(
    ("owner", "status", "payload", "message"),
    [
        ("../octocat", 200, [], "valid GitHub profile owner"),
        (OWNER, 404, {"message": "Not Found"}, "HTTP 404"),
        (OWNER, 403, {"message": "Private provider detail"}, "HTTP 403"),
        (OWNER, 200, {}, "malformed repository listing"),
        (OWNER, 200, [{"name": "broken"}], "malformed repository entry"),
    ],
)
def test_profile_discovery_errors_are_domain_errors(owner, status, payload, message) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert owner == OWNER
        return httpx.Response(status, json=payload)

    with httpx.Client(base_url=GitHubClient.base_url, transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(GitHubClientError, match=message):
            GitHubClient(client=http).list_public_repositories(owner)


def integration_transport(
    requested_repositories: list[str], *, truncated: bool = False
) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == PROFILE_PATH:
            return httpx.Response(
                200, json=[repository("Zebra"), repository("apple", fork=True), repository("Banana")]
            )
        _, _, owner, name, *_ = path.split("/")
        assert owner == OWNER
        base = f"/repos/{OWNER}/{name}"
        if request.url.raw_path == f"{base}/commits/release%2Fv1".encode():
            requested_repositories.append(name)
            return httpx.Response(200, json={"sha": COMMIT, "commit": {"tree": {"sha": TREE}}})
        blob_url = f"{GitHubClient.base_url}{base}/git/blobs/{BLOB}"
        if path == f"{base}/git/trees/{TREE}":
            entry = {"mode": "100644", "type": "blob", "sha": BLOB, "size": len(CONTENT), "url": blob_url}
            return httpx.Response(
                200,
                json={
                    "sha": TREE,
                    "truncated": truncated,
                    "tree": [{"path": "app.py", **entry}, {"path": "image.png", **entry}],
                },
            )
        assert str(request.url) == blob_url
        return httpx.Response(200, content=CONTENT)

    return httpx.MockTransport(respond)


@pytest.mark.parametrize(
    ("repositories", "include_forks", "expected"),
    [(None, False, ["Banana", "Zebra"]), (["OCTOCAT/Apple", "apple"], True, ["apple"])],
)
def test_portfolio_ingests_only_selected_public_repositories(repositories, include_forks, expected):
    seen: list[str] = []
    with httpx.Client(base_url=GitHubClient.base_url, transport=integration_transport(seen)) as http:
        result = ingest_public_profile(
            GitHubClient(client=http), OWNER, repositories=repositories, include_forks=include_forks
        )

    assert seen == expected
    assert [snapshot.repository for snapshot in result.snapshots] == expected
    assert [(source.repository, source.commit_sha, source.path) for source in result.sources] == [
        (name, COMMIT, "app.py") for name in expected
    ]
    assert all(f"/blob/{COMMIT}/" in source.source_url for source in result.sources)
    assert [(item.repository, item.path) for item in result.skipped] == [
        (name, "image.png") for name in expected
    ]


@pytest.mark.parametrize(
    ("requested", "message"),
    [("apple", "is a fork"), ("someone-else/Banana", "is not a public repository"), ("missing", "is not a public repository")],
)
def test_invalid_selection_fails_before_ingesting_any_repository(requested, message) -> None:
    seen: list[str] = []
    with httpx.Client(base_url=GitHubClient.base_url, transport=integration_transport(seen)) as http:
        with pytest.raises(GitHubClientError, match=message):
            ingest_public_profile(GitHubClient(client=http), OWNER, repositories=["Banana", requested])
    assert seen == []


def test_portfolio_fails_if_a_tree_is_incomplete() -> None:
    transport = integration_transport([], truncated=True)
    with httpx.Client(base_url=GitHubClient.base_url, transport=transport) as http:
        with pytest.raises(TruncatedTreeError):
            ingest_public_profile(GitHubClient(client=http), OWNER)
