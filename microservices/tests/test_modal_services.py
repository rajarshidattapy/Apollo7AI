import importlib.util
from pathlib import Path

import httpx
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1] / "video/orpheus_video/modal_services.py"
)
spec = importlib.util.spec_from_file_location("modal_services", SOURCE)
modal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modal)

PNG = modal.PNG_SIGNATURE + b"data"


def prediction(*values: float) -> dict:
    return {
        "timeline": [
            {"second": index, "activation": value} for index, value in enumerate(values)
        ]
    }


def test_steady_and_very_short_clips_have_no_weak_moments() -> None:
    assert modal.engagement(prediction(0.12, 0.12, 0.13, 0.12))["weak_moments"] == []
    assert modal.engagement(prediction(0.2, 0.0))["weak_moments"] == []
    assert modal.engagement(prediction(0, 0, 0, 0))["weak_moments"] == []


def test_a_dip_and_a_fading_ending_are_weak() -> None:
    dip = modal.engagement(prediction(0.1, 0.02, 0.1, 0.1))
    assert dip["weakest_second"] == 1
    assert len(dip["weak_moments"]) == 1
    fading = modal.engagement(prediction(0.12, 0.12, 0.095, 0.095))
    assert "second half" in fading["weak_moments"][0]


def test_facefusion_sends_both_images_and_retries_a_dropped_connection() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("dropped")
        assert request.url == "https://face.example/swap"
        assert request.headers["X-FaceFusion-Token"] == "secret"
        body = request.read()
        assert b'name="source"' in body and b'name="target"' in body
        return httpx.Response(200, content=PNG)

    client = modal.FaceFusionClient(
        "https://face.example/", "secret", transport=httpx.MockTransport(handler)
    )
    assert client.swap(PNG, PNG) == PNG
    assert len(calls) == 2


def test_service_errors_are_reported() -> None:
    client = modal.TribeClient(
        "https://tribe.example",
        "secret",
        transport=httpx.MockTransport(lambda _: httpx.Response(401, text="no")),
    )
    with pytest.raises(modal.ModalServiceError, match="HTTP 401"):
        client.predict(b"video")
