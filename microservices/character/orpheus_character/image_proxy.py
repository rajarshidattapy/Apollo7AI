from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
from typing import Any

from .elevenlabs_flows import GeneratedMedia


class ProxyRequestError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = status_code is not None and (
            status_code == 429 or status_code >= 500
        )


class DatabricksAppImageProxy:
    """Image client for workers that can only reach the private Databricks App."""

    def __init__(
        self,
        *,
        proxy_url: str,
        proxy_token: str,
        proxy_app_name: str = "",
        workspace_client: Any | None = None,
    ):
        if not proxy_url.startswith("https://"):
            raise ValueError("Image proxy URL must use HTTPS")
        proxy_token = proxy_token.strip()
        if not proxy_token:
            raise ValueError("Image proxy token is empty")
        if workspace_client is None:
            from databricks.sdk import WorkspaceClient

            workspace_client = WorkspaceClient()
        self.proxy_url = proxy_url.rstrip("/")
        self.proxy_token = proxy_token
        self.proxy_app_name = proxy_app_name.strip()
        self.workspace = workspace_client
        self._audience_headers: dict[str, str] | None = None

    async def _authorization_headers(self) -> dict[str, str]:
        if not self.proxy_app_name:
            return dict(self.workspace.config.authenticate())
        if self._audience_headers is not None:
            return dict(self._audience_headers)

        import httpx

        app = await asyncio.to_thread(
            self.workspace.apps.get,
            self.proxy_app_name,
        )
        audience = getattr(app, "oauth2_app_client_id", None)
        if not audience:
            raise ProxyRequestError(
                "Databricks App OAuth client ID is unavailable",
                status_code=502,
                code="proxy_oauth_audience_missing",
            )
        authorization = self.workspace.config.authenticate().get(
            "Authorization",
            "",
        )
        if not authorization.startswith("Bearer "):
            raise ProxyRequestError(
                "Lakeflow notebook authentication is unavailable",
                status_code=502,
                code="proxy_subject_token_missing",
            )
        subject_token = authorization.removeprefix("Bearer ").strip()
        token_url = f"{self.workspace.config.host.rstrip('/')}/oidc/v1/token"
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                token_url,
                data={
                    "grant_type": (
                        "urn:ietf:params:oauth:grant-type:token-exchange"
                    ),
                    "subject_token": subject_token,
                    "subject_token_type": (
                        "urn:databricks:params:oauth:token-type:"
                        "personal-access-token"
                    ),
                    "requested_token_type": (
                        "urn:ietf:params:oauth:token-type:access_token"
                    ),
                    "scope": "all-apis",
                    "audience": audience,
                },
            )
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        access_token = (
            payload.get("access_token") if isinstance(payload, dict) else None
        )
        if response.status_code >= 300 or not access_token:
            raise ProxyRequestError(
                "Databricks App audience token exchange failed",
                status_code=response.status_code,
                code="proxy_token_exchange_failed",
            )
        self._audience_headers = {
            "Authorization": f"Bearer {access_token}",
        }
        return dict(self._audience_headers)

    async def generate(
        self, *, model: str, prompt: str, references: Sequence[bytes]
    ) -> GeneratedMedia:
        import httpx

        headers = await self._authorization_headers()
        headers["X-Orpheus-Worker-Token"] = self.proxy_token
        try:
            async with httpx.AsyncClient(
                timeout=240.0, follow_redirects=False
            ) as client:
                response = await client.post(
                    f"{self.proxy_url}/api/internal/images/edit",
                    headers=headers,
                    data={"model": model, "prompt": prompt},
                    files=[
                        ("image", (f"reference-{index}.png", content, "image/png"))
                        for index, content in enumerate(references)
                    ],
                )
        except httpx.TransportError as error:
            raise ProxyRequestError(
                "The image proxy could not be reached",
                status_code=503,
                code="proxy_unreachable",
            ) from error
        try:
            decoded = response.json()
            payload = decoded if isinstance(decoded, dict) else {}
        except ValueError:
            payload = {}
        if response.status_code >= 300:
            detail = payload.get("detail")
            detail = detail if isinstance(detail, dict) else payload
            raise ProxyRequestError(
                str(detail.get("message") or "Image proxy request failed"),
                status_code=response.status_code,
                code=detail.get("code"),
            )
        if not payload.get("content_base64"):
            raise ProxyRequestError(
                "The image proxy returned no image data",
                code="proxy_response_invalid",
            )
        return GeneratedMedia(
            content=base64.b64decode(payload["content_base64"]),
            mime_type=str(payload.get("mime_type") or "image/png"),
            generation_id=str(payload.get("generation_id") or ""),
            model=model,
        )
