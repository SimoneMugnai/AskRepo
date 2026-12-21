from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from backend.github.client import GitHubClient
from backend.github.exceptions import GitHubClientError
from backend.github.filters import is_ingestion_candidate
from backend.ingestion import ingest_repository


def main() -> None:
    """List or ingest files tracked in a GitHub repository."""
    parser = argparse.ArgumentParser(description="Inspect a GitHub repository")
    parser.add_argument("owner", help="GitHub account or organization")
    parser.add_argument("repository", help="Repository name")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--ingestion-only",
        action="store_true",
        help="Show only files selected for ingestion",
    )
    mode.add_argument(
        "--ingest",
        action="store_true",
        help="Download selected source text and emit an ingestion result as JSON",
    )
    parser.add_argument(
        "--ref",
        default="HEAD",
        help="Branch, tag, or commit to inspect (default: HEAD)",
    )
    arguments = parser.parse_args()

    try:
        with GitHubClient() as client:
            if arguments.ingest:
                result = ingest_repository(
                    client, arguments.owner, arguments.repository, arguments.ref
                )
                json.dump(asdict(result), sys.stdout, indent=2)
                print()
                return
            files = client.list_files(
                owner=arguments.owner,
                repository=arguments.repository,
                ref=arguments.ref,
            )
    except GitHubClientError as error:
        parser.exit(1, f"error: {error}\n")

    if arguments.ingestion_only:
        files = [file for file in files if is_ingestion_candidate(file)]

    for file in files:
        print(file.path)

    print(f"\nFound {len(files)} files.")


if __name__ == "__main__":
    main()
