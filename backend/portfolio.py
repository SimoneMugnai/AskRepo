"""Discover and ingest public repositories from a GitHub profile."""

import argparse
import json
from dataclasses import asdict, dataclass

from backend.github.client import GitHubClient
from backend.github.exceptions import GitHubClientError
from backend.github.models import GitHubSnapshot
from backend.ingestion import ingest_repository
from backend.sources import SourceRecord


@dataclass(frozen=True, slots=True)
class PortfolioSkippedFile:
    repository: str
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    snapshots: tuple[GitHubSnapshot, ...]
    sources: tuple[SourceRecord, ...]
    skipped: tuple[PortfolioSkippedFile, ...]


def ingest_public_profile(
    client: GitHubClient,
    owner: str,
    *,
    repositories: list[str] | None = None,
    include_forks: bool = False,
) -> PortfolioResult:
    """Ingest pinned default-branch snapshots from the selected public repositories."""
    available = client.list_public_repositories(owner)
    selected_names: set[str] | None = None
    if repositories is not None:
        by_name = {repo.name.casefold(): repo for repo in available}
        selected_names = set()
        for requested in repositories:
            parts = requested.casefold().split("/")
            if len(parts) == 1 or (len(parts) == 2 and parts[0] == owner.casefold()):
                repository = by_name.get(parts[-1])
            else:
                repository = None
            if repository is None:
                raise GitHubClientError(f"{requested!r} is not a public repository of {owner}.")
            if repository.fork and not include_forks:
                raise GitHubClientError(f"{requested!r} is a fork. Enable include_forks to ingest it.")
            selected_names.add(repository.name.casefold())

    snapshots: list[GitHubSnapshot] = []
    sources: list[SourceRecord] = []
    skipped: list[PortfolioSkippedFile] = []
    for repo in available:
        if repo.fork and not include_forks:
            continue
        if selected_names is not None and repo.name.casefold() not in selected_names:
            continue

        result = ingest_repository(client, repo.owner, repo.name, repo.default_branch)
        snapshots.append(result.snapshot)
        sources.extend(result.sources)
        skipped.extend(
            PortfolioSkippedFile(repo.name, file.path, file.reason) for file in result.skipped
        )
    return PortfolioResult(tuple(snapshots), tuple(sources), tuple(skipped))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner", help="GitHub profile owner")
    parser.add_argument(
        "--repository", action="append", metavar="NAME",
        help="Ingest a public repository by name. Repeat to select multiple repositories.",
    )
    parser.add_argument("--include-forks", action="store_true", help="Include public forks")
    args = parser.parse_args(argv)
    try:
        with GitHubClient() as client:
            result = ingest_public_profile(
                client, args.owner, repositories=args.repository, include_forks=args.include_forks
            )
    except GitHubClientError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
