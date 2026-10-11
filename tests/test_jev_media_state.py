"""Blind canonical public-card wire schema regression, FR-031 / US-027."""
import json

import httpx
import pytest

from spamogon.detection.jev import PublicCard, classify


@pytest.mark.parametrize("has_media,visibility", [
    (True, "attachment contents unavailable"),
    (False, "no attachment"),
])
async def test_public_card_state_has_exact_media_visibility_contract(has_media, visibility):
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "answers": {"classification": {
                "type": "choice", "choice": "ham", "confidence": .8,
                "probabilities": {"ham": .8, "spam": .1, "uncertain": .1},
            }},
        })

    card = PublicCard(text="Public synthetic item caption", rules="Personal items allowed",
                      has_media=has_media, approved_public=True, contains_private_data=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await classify(card, client=client, token="test-placeholder")
    assert result.status == "ok" and len(captured) == 1
    assert captured[0]["state"] == {
        "text": "Public synthetic item caption",
        "rules": "Personal items allowed",
        "has_media": has_media,
        "media_visibility": visibility,
    }
    assert isinstance(captured[0]["state"]["has_media"], bool)
