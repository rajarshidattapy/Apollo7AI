"""Access tokens for calling Databricks Apps."""

from __future__ import annotations

from urllib.parse import urlparse

from app.config import settings
from app.core.lakebase import _workspace_client


def service_token(static_token: str | None, base_url: str) -> str | None:
    """Return the configured token, or the backend's own token for Databricks Apps.

    Databricks tokens last an hour. The SDK caches and renews them.
    """
    if static_token:
        return static_token
    host = urlparse(base_url).hostname or ""
    if not host.endswith(".databricksapps.com") or not settings.databricks_client_id:
        return None
    header = _workspace_client().config.authenticate()["Authorization"]
    return header.removeprefix("Bearer ")
