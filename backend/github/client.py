"""A small synchronous client for the GitHub REST API."""

from __future__ import annotations

import os
import re
from hashlib import sha1
from typing import Any
from urllib.parse import quote

import httpx

from .exceptions import BlobTooLargeError, GitHubClientError, TruncatedTreeError
from .models import GitHubFile, GitHubRepository, GitHubSnapshot

_OBJECT_ID = re.compile(r"[0-9a-f]{40}")
_ENTRY_MODES = {
    "blob": {"100644", "100755", "120000"},
    "tree": {"040000"},
    "commit": {"160000"},
}


class GitHubClient:
    """Read immutable repository snapshots from GitHub.

    Public repositories work without a token. Setting GITHUB_TOKEN raises
    GitHub's rate limit and permits access to authorized private repositories.
    """

    base_url = "https://api.github.com"

    def __init__(
        self,
        token: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_token = token if token is not None else os.getenv("GITHUB_TOKEN")
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if resolved_token:
            headers["Authorization"] = f"Bearer {resolved_token}"

        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=20.0,
        )

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying connection pool when this client owns it."""
        if self._owns_client:
            self._client.close()

    def list_public_repositories(self, owner: str) -> list[GitHubRepository]:
        """Return all public repositories owned by the profile, ordered by name."""
        if not re.fullmatch(r"[a-zA-Z0-9-]+", owner):
            raise GitHubClientError("A valid GitHub profile owner is required.")

        repositories: dict[str, GitHubRepository] = {}
        endpoint = f"/users/{owner}/repos"
        operation = f"list public repositories for {owner}"
        page = 1
        while True:
            response, payload = self._request_json(
                endpoint,
                operation,
                params={"type": "owner", "sort": "full_name", "per_page": "100", "page": str(page)},
            )
            if not isinstance(payload, list):
                raise GitHubClientError("GitHub returned a malformed repository listing.")
            for entry in payload:
                repository = self._to_public_repository(entry, owner)
                if repository is None:
                    continue
                key = repository.name.casefold()
                if key in repositories:
                    raise GitHubClientError("GitHub returned duplicate repositories in the listing.")
                repositories[key] = repository
            if "next" not in response.links:
                return [repositories[key] for key in sorted(repositories)]
            page += 1

    def list_files(
        self, owner: str, repository: str, ref: str = "HEAD"
    ) -> list[GitHubFile]:
        """Return file metadata at the commit resolved from ref."""
        return list(self.resolve_snapshot(owner, repository, ref).files)

    def resolve_snapshot(
        self, owner: str, repository: str, ref: str = "HEAD"
    ) -> GitHubSnapshot:
        """Resolve a ref once and list the complete tree of that commit."""
        repo_path = self._repo_path(owner, repository)
        if ref in {"", ".", ".."}:
            raise GitHubClientError("A valid GitHub ref is required.")
        resolved = self._get_json(
            f"{repo_path}/commits/{quote(ref, safe='')}",
            f"resolve ref {ref!r} for {owner}/{repository}",
        )
        commit_sha = resolved.get("sha")
        commit = resolved.get("commit")
        tree = commit.get("tree") if isinstance(commit, dict) else None
        tree_sha = tree.get("sha") if isinstance(tree, dict) else None
        if not self._is_object_id(commit_sha) or not self._is_object_id(tree_sha):
            raise GitHubClientError("GitHub returned a malformed commit response.")
        if self._is_object_id(ref) and commit_sha != ref:
            raise GitHubClientError("GitHub returned a different commit than requested.")

        payload = self._get_json(
            f"{repo_path}/git/trees/{tree_sha}",
            f"list the tree for {owner}/{repository}@{commit_sha}",
            params={"recursive": "1"},
        )
        if payload.get("truncated") is True:
            raise TruncatedTreeError(
                f"GitHub truncated the tree for {owner}/{repository}@{commit_sha}."
            )
        entries = payload.get("tree")
        if (
            payload.get("truncated") is not False
            or payload.get("sha") != tree_sha
            or not isinstance(entries, list)
        ):
            raise GitHubClientError("GitHub returned a malformed tree response.")

        files: list[GitHubFile] = []
        paths: set[str] = set()
        for entry in entries:
            self._validate_tree_entry(entry)
            path = entry["path"]
            if path in paths:
                raise GitHubClientError("GitHub returned duplicate paths in the tree.")
            paths.add(path)
            if entry["type"] == "blob":
                files.append(self._to_file(entry))
        return GitHubSnapshot(
            owner=owner,
            repository=repository,
            ref=ref,
            commit_sha=commit_sha,
            files=tuple(sorted(files, key=lambda file: file.path)),
        )

    def download_blob(
        self, owner: str, repository: str, file: GitHubFile, *, max_bytes: int
    ) -> bytes:
        """Fetch bounded raw bytes for a blob previously selected from the tree."""
        if not self._is_object_id(file.sha):
            raise GitHubClientError("A valid GitHub blob SHA is required.")
        endpoint = f"{self._repo_path(owner, repository)}/git/blobs/{file.sha}"
        operation = f"download {file.path!r} from {owner}/{repository}"
        content = bytearray()
        try:
            with self._client.stream(
                "GET",
                endpoint,
                headers={
                    "Accept": "application/vnd.github.raw+json",
                    "Accept-Encoding": "identity",
                },
                follow_redirects=False,
            ) as response:
                self._check_status(response, operation)
                for chunk in response.iter_bytes(chunk_size=64 * 1024):
                    if len(content) + len(chunk) > max_bytes:
                        raise BlobTooLargeError(f"{file.path!r} exceeds {max_bytes} bytes.")
                    content.extend(chunk)
        except httpx.HTTPError:
            raise GitHubClientError(f"Could not {operation} due to a network error.") from None

        digest = sha1(f"blob {len(content)}\0".encode("ascii"), usedforsecurity=False)
        digest.update(content)
        if digest.hexdigest() != file.sha:
            raise GitHubClientError(f"GitHub returned content for the wrong blob at {file.path!r}.")
        return bytes(content)

    def _get_json(
        self, endpoint: str, operation: str, *, params: dict[str, str] | None = None
    ) -> dict[str, Any]:
        _, payload = self._request_json(endpoint, operation, params=params)
        if not isinstance(payload, dict):
            raise GitHubClientError(f"GitHub returned an unexpected response while attempting to {operation}.")
        return payload

    def _request_json(
        self, endpoint: str, operation: str, *, params: dict[str, str] | None = None
    ) -> tuple[httpx.Response, Any]:
        try:
            response = self._client.get(endpoint, params=params, follow_redirects=False)
            self._check_status(response, operation)
            payload = response.json()
        except httpx.HTTPError:
            raise GitHubClientError(f"Could not {operation} due to a network error.") from None
        except ValueError:
            raise GitHubClientError(f"GitHub returned invalid JSON while attempting to {operation}.") from None
        return response, payload

    @staticmethod
    def _check_status(response: httpx.Response, operation: str) -> None:
        if not response.is_success:
            raise GitHubClientError(f"Could not {operation}. GitHub returned HTTP {response.status_code}.")

    @staticmethod
    def _repo_path(owner: str, repository: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9-]+", owner) or (
            not re.fullmatch(r"[a-zA-Z0-9_.-]+", repository) or repository in {".", ".."}
        ):
            raise GitHubClientError("A valid GitHub owner and repository name are required.")
        return f"/repos/{owner}/{repository}"

    @staticmethod
    def _is_object_id(value: object) -> bool:
        return isinstance(value, str) and _OBJECT_ID.fullmatch(value) is not None

    @classmethod
    def _to_public_repository(cls, entry: object, owner: str) -> GitHubRepository | None:
        malformed = "GitHub returned a malformed repository entry."
        if not isinstance(entry, dict) or type(entry.get("private")) is not bool:
            raise GitHubClientError(malformed)
        if entry["private"] or entry.get("visibility", "public") != "public":
            return None

        account = entry.get("owner")
        login = account.get("login") if isinstance(account, dict) else None
        name, branch, fork, size = (
            entry.get("name"), entry.get("default_branch"), entry.get("fork"), entry.get("size")
        )
        if (
            not isinstance(login, str)
            or login.casefold() != owner.casefold()
            or not isinstance(name, str)
            or not isinstance(branch, str)
            or branch in {"", ".", ".."}
            or type(fork) is not bool
            or type(size) is not int
            or size < 0
        ):
            raise GitHubClientError(malformed)
        cls._repo_path(login, name)
        return GitHubRepository(login, name, branch, fork, size)

    @classmethod
    def _validate_tree_entry(cls, entry: object) -> None:
        if not isinstance(entry, dict):
            raise GitHubClientError("GitHub returned a malformed tree entry.")
        path, kind, mode = entry.get("path"), entry.get("type"), entry.get("mode")
        if (
            not isinstance(path, str)
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or "\x00" in path
            or not isinstance(kind, str)
            or not isinstance(mode, str)
            or mode not in _ENTRY_MODES.get(kind, ())
            or not cls._is_object_id(entry.get("sha"))
        ):
            raise GitHubClientError("GitHub returned a malformed tree entry.")

    @staticmethod
    def _to_file(entry: dict[str, Any]) -> GitHubFile:
        size = entry.get("size")
        url = entry.get("url")
        if size is not None and (type(size) is not int or size < 0):
            raise GitHubClientError("GitHub returned an invalid file size.")
        if not isinstance(url, str) or not url:
            raise GitHubClientError("GitHub returned a file entry without a URL.")
        return GitHubFile(
            path=entry["path"], sha=entry["sha"], size=size, url=url, mode=entry["mode"]
        )
