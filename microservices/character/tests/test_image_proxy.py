from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from orpheus_character.image_proxy import (
    DatabricksAppImageProxy,
    ProxyRequestError,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class FakeWorkspace:
    def __init__(self):
        self.config = SimpleNamespace(
            host="https://workspace.example.com",
            authenticate=lambda: {"Authorization": "Bearer notebook-token"},
        )
        self.apps = SimpleNamespace(
            get=lambda name: SimpleNamespace(
                name=name,
                oauth2_app_client_id="app-oauth-client-id",
            )
        )


@pytest.mark.asyncio
async def test_lakeflow_token_is_exchanged_for_app_audience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            calls.append(("client", kwargs))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, **kwargs):
            calls.append((url, kwargs))
            if url.endswith("/oidc/v1/token"):
                return FakeResponse(200, {"access_token": "audience-token"})
            return FakeResponse(
                200,
                {
                    "content_base64": "aW1hZ2U=",
                    "mime_type": "image/png",
                    "generation_id": "gen_proxy",
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    proxy = DatabricksAppImageProxy(
        proxy_url="https://app.example.com",
        proxy_app_name="character-app",
        proxy_token="shared-token",
        workspace_client=FakeWorkspace(),
    )
    response = await proxy.generate(
        model="gemini-3-pro-image", prompt="prompt", references=[b"png"]
    )

    exchange = next(call for call in calls if call[0].endswith("/oidc/v1/token"))
    assert exchange[1]["data"]["subject_token"] == "notebook-token"
    assert exchange[1]["data"]["audience"] == "app-oauth-client-id"
    app_call = next(
        call for call in calls if call[0].endswith("/images/edit")
    )
    assert app_call[1]["headers"]["Authorization"] == "Bearer audience-token"
    assert app_call[1]["headers"]["X-Orpheus-Worker-Token"] == "shared-token"
    assert response.generation_id == "gen_proxy"
    assert response.content == b"image"


@pytest.mark.asyncio
async def test_failed_audience_exchange_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, **kwargs):
            return FakeResponse(401, {"error": "sensitive-provider-response"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    proxy = DatabricksAppImageProxy(
        proxy_url="https://app.example.com",
        proxy_app_name="character-app",
        proxy_token="shared-token",
        workspace_client=FakeWorkspace(),
    )

    with pytest.raises(ProxyRequestError) as captured:
        await proxy.generate(
            model="gemini-3-pro-image", prompt="prompt", references=[b"png"]
        )
    assert captured.value.code == "proxy_token_exchange_failed"
    assert captured.value.status_code == 401
    assert "sensitive-provider-response" not in str(captured.value)
