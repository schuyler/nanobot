"""Tests for ProviderConfig and other schema round-trip behavior."""

import json

from nanobot.config.loader import load_config


def test_extra_body_round_trips_through_config_load(tmp_path) -> None:
    """extra_body on a provider config should survive load_config."""
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "providers": {
                "custom": {
                    "apiBase": "http://localhost:8080/v1",
                    "extraBody": {"id_slot": 0, "nested": {"key": "val"}},
                }
            }
        }),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.providers.custom.extra_body == {
        "id_slot": 0, "nested": {"key": "val"},
    }
