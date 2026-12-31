from __future__ import annotations

import httpx

from orpheus_video.proxy import (
    DatabricksProviderProxy,
    ProviderProxyError,
)


def test_provider_proxy_preserves_stable_provider_error() -> None:
    request = httpx.Request("POST", "https://video.example/internal")
    response = httpx.Response(
        403,
        request=request,
        json={
            "error": {
                "code": "elevenlabs_access_denied",
                "message": (
                    "The elevenlabs API key was rejected or lacks access."
                ),
                "retryable": False,
                "request_id": "request",
                "details": {},
            }
        },
    )

    try:
        DatabricksProviderProxy._decode(response)
    except ProviderProxyError as error:
        assert error.code == "elevenlabs_access_denied"
        assert error.status_code == 403
        assert error.retryable is False
    else:
        raise AssertionError("Expected ProviderProxyError")
