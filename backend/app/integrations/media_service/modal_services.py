"""Clients for the hosted TRIBE v2 (engagement) and FaceFusion (face lock) services.

This file is copied verbatim into the backend and the video service, because they
are deployed separately. Change both copies together
(microservices/tests/test_shared_copies.py checks that they match).
"""

from __future__ import annotations

import threading
from statistics import fmean
from typing import Any

import httpx

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# A cold GPU container takes a minute or two to answer.
TIMEOUT = httpx.Timeout(300, connect=30)
# FaceFusion drops connections when it receives requests in parallel.
_swap_lock = threading.Lock()


class ModalServiceError(RuntimeError):
    pass


class _ModalClient:
    name = ""
    token_header = ""

    def __init__(
        self, url: str, token: str, *, transport: httpx.BaseTransport | None = None
    ):
        self._url = url.strip().rstrip("/")
        self._headers = {self.token_header: token.strip()}
        self._transport = transport

    def _post(self, path: str, files: dict[str, Any]) -> httpx.Response:
        # Both calls only compute a result, so repeating one is safe.
        for attempt in (1, 2):
            try:
                with httpx.Client(
                    timeout=TIMEOUT, follow_redirects=True, transport=self._transport
                ) as client:
                    response = client.post(
                        f"{self._url}{path}", headers=self._headers, files=files
                    )
            except httpx.HTTPError as error:
                if attempt == 2:
                    raise ModalServiceError(
                        f"{self.name} could not be reached: {type(error).__name__}"
                    ) from error
                continue
            if response.status_code >= 400:
                raise ModalServiceError(
                    f"{self.name} returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            return response
        raise AssertionError("unreachable")


class TribeClient(_ModalClient):
    name = "TRIBE"
    token_header = "X-Tribe-Token"

    def predict(self, video: bytes) -> dict[str, Any]:
        """Return the predicted brain response, second by second (60 s maximum)."""
        response = self._post("/predict", {"file": ("clip.mp4", video, "video/mp4")})
        try:
            payload = response.json()
        except ValueError as error:
            raise ModalServiceError("TRIBE returned invalid JSON.") from error
        if not isinstance(payload, dict) or not payload.get("timeline"):
            raise ModalServiceError("TRIBE returned no timeline.")
        return payload


class FaceFusionClient(_ModalClient):
    name = "FaceFusion"
    token_header = "X-FaceFusion-Token"

    def swap(self, source: bytes, target: bytes) -> bytes:
        """Put the face in ``source`` onto the face in ``target``. PNG in and out."""
        with _swap_lock:
            response = self._post(
                "/swap",
                {
                    "source": ("source.png", source, "image/png"),
                    "target": ("target.png", target, "image/png"),
                },
            )
        if not response.content.startswith(PNG_SIGNATURE):
            raise ModalServiceError("FaceFusion did not return a PNG image.")
        return response.content


def engagement(prediction: dict[str, Any]) -> dict[str, Any]:
    """Find weak moments in a TRIBE prediction.

    TRIBE's activations are not calibrated against real audiences, so a clip is
    only compared with itself: there is no absolute score.
    """
    points = [
        (float(item["second"]), float(item["activation"]))
        for item in prediction["timeline"]
    ]
    values = [value for _, value in points]
    mean = fmean(values)
    scale = fmean(abs(value) for value in values) or 1.0
    weakest_second, weakest = min(points, key=lambda point: point[1])
    drop = (mean - weakest) / scale
    middle = len(values) // 2
    late_change = (
        (fmean(values[middle:]) - fmean(values[:middle])) / scale if middle else 0.0
    )
    weak_moments: list[str] = []
    if len(values) >= 4:  # Shorter timelines are too noisy to judge.
        if drop >= 0.25:
            weak_moments.append(
                f"Predicted engagement dips {drop:.0%} below the clip's average "
                f"around {weakest_second:.0f}s."
            )
        if late_change <= -0.15:
            weak_moments.append(
                f"Predicted engagement falls {-late_change:.0%} in the second half."
            )
    return {
        "mean_activation": round(mean, 5),
        "weakest_second": weakest_second,
        "weakest_drop": round(drop, 3),
        "late_change": round(late_change, 3),
        "weak_moments": weak_moments,
        "timeline": prediction["timeline"],
    }
