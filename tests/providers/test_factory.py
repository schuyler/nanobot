"""Tests for nanobot.providers.factory.build_provider.

These tests are written BEFORE the implementation exists (Red TDD phase).
They will fail until the production code is added.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from nanobot.config.schema import Config


def _make_config(
    *,
    provider_name: str = "openrouter",
    api_key: str | None = "sk-or-test",
    model: str = "anthropic/claude-3-haiku",
    temperature: float = 0.5,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
) -> Config:
    """Build a Config with the given provider credentials preset."""
    config = Config()
    config.agents.defaults.model = model
    config.agents.defaults.temperature = temperature
    config.agents.defaults.max_tokens = max_tokens
    config.agents.defaults.reasoning_effort = reasoning_effort
    # Set api_key on the named provider slot
    provider_cfg = getattr(config.providers, provider_name, None)
    if provider_cfg is not None and api_key is not None:
        provider_cfg.api_key = api_key
    return config


# ---------------------------------------------------------------------------
# build_provider — module importability
# ---------------------------------------------------------------------------


def test_build_provider_is_importable() -> None:
    """nanobot.providers.factory.build_provider must exist and be callable."""
    from nanobot.providers.factory import build_provider
    assert callable(build_provider)


# ---------------------------------------------------------------------------
# build_provider — correct backend for known provider names
# ---------------------------------------------------------------------------


def test_build_provider_openrouter_returns_openai_compat_provider() -> None:
    """build_provider with provider_name='openrouter' returns OpenAICompatProvider."""
    from nanobot.providers.factory import build_provider
    from nanobot.providers.openai_compat_provider import OpenAICompatProvider

    config = _make_config(provider_name="openrouter", api_key="sk-or-test")

    with patch("nanobot.providers.openai_compat_provider.AsyncOpenAI"):
        provider = build_provider(config, provider_name="openrouter", model="anthropic/claude-3-haiku")

    assert isinstance(provider, OpenAICompatProvider)


def test_build_provider_anthropic_returns_anthropic_provider() -> None:
    """build_provider with provider_name='anthropic' returns AnthropicProvider."""
    from nanobot.providers.anthropic_provider import AnthropicProvider
    from nanobot.providers.factory import build_provider

    config = _make_config(provider_name="anthropic", api_key="sk-ant-test", model="claude-3-haiku")

    with patch("anthropic.AsyncAnthropic"):
        provider = build_provider(config, provider_name="anthropic", model="claude-3-haiku")

    assert isinstance(provider, AnthropicProvider)


# ---------------------------------------------------------------------------
# build_provider — GenerationSettings attachment
# ---------------------------------------------------------------------------


def test_build_provider_attaches_generation_settings() -> None:
    """build_provider attaches GenerationSettings from config defaults."""
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.factory import build_provider

    config = _make_config(
        provider_name="openrouter",
        api_key="sk-or-test",
        temperature=0.3,
        max_tokens=1024,
        reasoning_effort="medium",
    )

    with patch("nanobot.providers.openai_compat_provider.AsyncOpenAI"):
        provider = build_provider(config, provider_name="openrouter", model="anthropic/claude-3-haiku")

    assert hasattr(provider, "generation")
    assert isinstance(provider.generation, GenerationSettings)
    assert provider.generation.temperature == 0.3
    assert provider.generation.max_tokens == 1024
    assert provider.generation.reasoning_effort == "medium"


# ---------------------------------------------------------------------------
# build_provider — error cases
# ---------------------------------------------------------------------------


def test_build_provider_raises_value_error_for_unknown_provider() -> None:
    """build_provider raises ValueError for an unrecognized provider name."""
    from nanobot.providers.factory import build_provider

    config = Config()

    with pytest.raises(ValueError, match="not found"):
        build_provider(config, provider_name="nonexistent_provider_xyz")


def test_build_provider_raises_value_error_when_no_credentials() -> None:
    """build_provider raises ValueError when provider has no usable credentials."""
    from nanobot.providers.factory import build_provider

    config = Config()
    # openrouter is a real provider but has no api_key set
    config.providers.openrouter.api_key = None

    with pytest.raises(ValueError, match="(?i)(api.?key|credential|no.*key)"):
        build_provider(config, provider_name="openrouter", model="anthropic/claude-3-haiku")


# ---------------------------------------------------------------------------
# build_provider — no provider_name uses auto-detection
# ---------------------------------------------------------------------------


def test_build_provider_without_provider_name_uses_auto_detection() -> None:
    """build_provider without provider_name falls back to auto-detection path."""
    from nanobot.providers.factory import build_provider

    config = Config()
    config.providers.anthropic.api_key = "sk-ant-test"
    config.agents.defaults.model = "claude-3-haiku"

    with patch("anthropic.AsyncAnthropic"):
        provider = build_provider(config)

    from nanobot.providers.anthropic_provider import AnthropicProvider
    assert isinstance(provider, AnthropicProvider)


# ---------------------------------------------------------------------------
# resolve_subsystem_providers
# ---------------------------------------------------------------------------


def test_resolve_subsystem_providers_returns_expected_keys() -> None:
    """resolve_subsystem_providers returns a dict with the five expected keys."""
    from nanobot.providers.factory import resolve_subsystem_providers

    config = Config()
    provider = MagicMock()

    result = resolve_subsystem_providers(config, provider, "main-model")

    assert isinstance(result, dict)
    assert set(result.keys()) == {
        "consolidator_provider", "consolidator_model",
        "dream_provider", "dream_model", "dream_config",
    }


def test_resolve_subsystem_providers_no_config_returns_none() -> None:
    """resolve_subsystem_providers returns None for providers/models when not configured."""
    from nanobot.providers.factory import resolve_subsystem_providers

    config = Config()
    provider = MagicMock()

    result = resolve_subsystem_providers(config, provider, "main-model")

    assert result["consolidator_provider"] is None
    assert result["consolidator_model"] is None
    assert result["dream_provider"] is None
    assert result["dream_model"] is None
    assert result["dream_config"] is not None


def test_resolve_subsystem_providers_model_only_override() -> None:
    """Model-only config returns None provider and the configured model."""
    from nanobot.providers.factory import resolve_subsystem_providers

    config = Config()
    config.agents.defaults.consolidator.model = "override-model"
    provider = MagicMock()

    result = resolve_subsystem_providers(config, provider, "main-model")

    assert result["consolidator_provider"] is None
    assert result["consolidator_model"] == "override-model"


def test_resolve_subsystem_providers_raises_on_invalid_provider() -> None:
    """resolve_subsystem_providers raises ValueError for invalid provider name."""
    from nanobot.providers.factory import resolve_subsystem_providers

    config = Config()
    config.agents.defaults.consolidator.provider = "nonexistent_xyz"
    provider = MagicMock()

    with pytest.raises(ValueError, match="not found"):
        resolve_subsystem_providers(config, provider, "main-model")
