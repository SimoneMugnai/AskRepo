"""GitHub integration used by the ingestion pipeline."""

from .client import GitHubClient
from .models import GitHubFile, GitHubSnapshot

__all__ = ["GitHubClient", "GitHubFile", "GitHubSnapshot"]
