"""Tests for ConsolidatorConfig and DreamConfig provider field.

These tests are written BEFORE the implementation exists (Red TDD phase).
They will fail until the production code is added.
"""

from __future__ import annotations

import json

import pytest

from nanobot.config.loader import load_config
from nanobot.config.schema import DreamConfig


# ---------------------------------------------------------------------------
# ConsolidatorConfig schema tests
# ---------------------------------------------------------------------------


class TestConsolidatorConfigParsing:
    """ConsolidatorConfig parses correctly from JSON config."""

    def test_consolidator_config_provider_and_model_round_trip(self, tmp_path) -> None:
        """ConsolidatorConfig with provider and model round-trips through load_config."""
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({
                "agents": {
                    "defaults": {
                        "consolidator": {
                            "provider": "openrouter",
                            "model": "anthropic/claude-3-haiku",
                        }
                    }
                }
            }),
            encoding="utf-8",
        )
        config = load_config(config_path)
        assert config.agents.defaults.consolidator.provider == "openrouter"
        assert config.agents.defaults.consolidator.model == "anthropic/claude-3-haiku"

    def test_consolidator_config_defaults_to_none(self, tmp_path) -> None:
        """ConsolidatorConfig defaults to None for provider and model."""
        config_path = tmp_path / "config.json"
        config_path.write_text("{}", encoding="utf-8")
        config = load_config(config_path)
        assert config.agents.defaults.consolidator.provider is None
        assert config.agents.defaults.consolidator.model is None

    def test_consolidator_config_accepts_only_model_key(self, tmp_path) -> None:
        """ConsolidatorConfig.model accepts 'model' key (not 'model_override' alias)."""
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({
                "agents": {
                    "defaults": {
                        "consolidator": {
                            "model": "openrouter/gpt-4o-mini",
                        }
                    }
                }
            }),
            encoding="utf-8",
        )
        config = load_config(config_path)
        assert config.agents.defaults.consolidator.model == "openrouter/gpt-4o-mini"

    def test_consolidator_config_does_not_accept_model_override_alias(self, tmp_path) -> None:
        """ConsolidatorConfig.model does NOT accept 'model_override' as an alias.

        Unlike DreamConfig which has 'model_override' with aliases, ConsolidatorConfig
        uses 'model' directly with no aliases.
        """
        from nanobot.config.schema import ConsolidatorConfig

        # ConsolidatorConfig.model has no 'model_override' alias
        # so 'modelOverride' in JSON should be ignored (not raise, just not set model)
        cfg = ConsolidatorConfig.model_validate({"modelOverride": "some-model"})
        assert cfg.model is None

    def test_consolidator_config_camel_case_keys_accepted(self, tmp_path) -> None:
        """ConsolidatorConfig accepts camelCase keys (inherited from Base)."""
        from nanobot.config.schema import ConsolidatorConfig

        cfg = ConsolidatorConfig.model_validate({"provider": "anthropic", "model": "claude-3-haiku"})
        assert cfg.provider == "anthropic"
        assert cfg.model == "claude-3-haiku"


# ---------------------------------------------------------------------------
# DreamConfig provider field tests
# ---------------------------------------------------------------------------


class TestDreamConfigProviderField:
    """DreamConfig with new provider field parses correctly from JSON config."""

    def test_dream_config_accepts_provider_field(self, tmp_path) -> None:
        """DreamConfig with provider field round-trips through load_config."""
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({
                "agents": {
                    "defaults": {
                        "dream": {
                            "provider": "openrouter",
                        }
                    }
                }
            }),
            encoding="utf-8",
        )
        config = load_config(config_path)
        assert config.agents.defaults.dream.provider == "openrouter"

    def test_dream_config_provider_defaults_to_none(self) -> None:
        """DreamConfig.provider defaults to None when not set."""
        cfg = DreamConfig()
        assert cfg.provider is None

    def test_dream_config_provider_and_model_override_together(self, tmp_path) -> None:
        """DreamConfig accepts provider alongside model_override."""
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({
                "agents": {
                    "defaults": {
                        "dream": {
                            "provider": "anthropic",
                            "model": "claude-3-haiku",
                        }
                    }
                }
            }),
            encoding="utf-8",
        )
        config = load_config(config_path)
        assert config.agents.defaults.dream.provider == "anthropic"
        assert config.agents.defaults.dream.model_override == "claude-3-haiku"

    def test_dream_config_model_override_accepts_model_key(self) -> None:
        """DreamConfig.model_override still accepts 'model' key."""
        cfg = DreamConfig.model_validate({"model": "openrouter/claude-3"})
        assert cfg.model_override == "openrouter/claude-3"

    def test_dream_config_model_override_accepts_model_override_key(self) -> None:
        """DreamConfig.model_override accepts 'model_override' key."""
        cfg = DreamConfig.model_validate({"model_override": "openrouter/claude-3"})
        assert cfg.model_override == "openrouter/claude-3"

    def test_dream_config_model_override_accepts_camel_case_key(self) -> None:
        """DreamConfig.model_override accepts 'modelOverride' key."""
        cfg = DreamConfig.model_validate({"modelOverride": "openrouter/claude-3"})
        assert cfg.model_override == "openrouter/claude-3"
