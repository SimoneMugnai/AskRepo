"""Exceptions raised by the GitHub integration."""


class GitHubClientError(RuntimeError):
    """Raised when GitHub cannot provide repository data."""


class TruncatedTreeError(GitHubClientError):
    """GitHub omitted entries from the recursive tree listing."""


class BlobTooLargeError(GitHubClientError):
    """The downloaded bytes exceeded the ingestion limit."""
