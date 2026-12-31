from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVICES = ROOT / "microservices"


@pytest.mark.parametrize(
    "paths",
    [
        [
            SERVICES / "app/services/elevenlabs_flows.py",
            SERVICES / "character/orpheus_character/elevenlabs_flows.py",
            SERVICES / "video/orpheus_video/elevenlabs_flows.py",
            ROOT / "backend/app/integrations/media_service/elevenlabs_flows.py",
        ],
        [
            SERVICES / "app/services/llm.py",
            SERVICES / "audio/llm.py",
            SERVICES / "video/orpheus_video/llm.py",
        ],
        [
            SERVICES / "video/orpheus_video/modal_services.py",
            ROOT / "backend/app/integrations/media_service/modal_services.py",
        ],
    ],
)
def test_copies_match(paths: list[Path]) -> None:
    # read_text normalises line endings, which differ between checkouts.
    assert len({path.read_text(encoding="utf-8") for path in paths}) == 1
