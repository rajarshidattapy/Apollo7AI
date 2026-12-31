from types import SimpleNamespace

import pytest

from app.core import lakebase
from app.integrations import databricks_auth
from app.integrations.databricks_auth import service_token

APP_URL = "https://orpheus-video-dev-1.aws.databricksapps.com"


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimpleNamespace(authenticate=lambda: {"Authorization": "Bearer fresh"})
    monkeypatch.setattr(
        databricks_auth, "_workspace_client", lambda: SimpleNamespace(config=config)
    )
    monkeypatch.setattr(databricks_auth.settings, "databricks_client_id", "client")


@pytest.mark.parametrize(
    ("static", "url", "expected"),
    [
        (None, APP_URL, "fresh"),
        ("static", APP_URL, "static"),
        (None, "http://localhost:8003", None),
        # The token must only go to Databricks Apps.
        (None, "https://databricksapps.com.example.com", None),
    ],
)
def test_service_token(
    workspace: None, static: str | None, url: str, expected: str | None
) -> None:
    assert service_token(static, url) == expected


def test_service_token_needs_client_credentials(
    workspace: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(databricks_auth.settings, "databricks_client_id", None)
    assert service_token(None, APP_URL) is None


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+asyncpg"])
def test_database_url_uses_asyncpg(
    monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    monkeypatch.setattr(lakebase.settings, "database_url", f"{scheme}://u:p@h/db")
    assert lakebase.build_database_url() == "postgresql+asyncpg://u:p@h/db"
