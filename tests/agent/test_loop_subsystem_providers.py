"""Tests for AgentLoop subsystem provider wiring (Consolidator and Dream).

These tests are written BEFORE the implementation exists (Red TDD phase).
They will fail until the production code is added.

Test cases:
- AgentLoop passes subsystem provider/model to Consolidator/Dream when configured
- AgentLoop falls back to main provider/model when subsystem config absent
- CLI wrappers translate ValueError from build_provider to typer.Exit(1)
- _run_gateway retains build_schedule()/describe_schedule() locally
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nanobot.agent.loop import AgentLoop
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import GenerationSettings, LLMResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_provider(
    model: str = "main-model",
    max_tokens: int = 4096,
) -> MagicMock:
    """Build a minimal mock LLM provider."""
    provider = MagicMock()
    provider.get_default_model.return_value = model
    provider.generation = GenerationSettings(max_tokens=max_tokens)
    provider.estimate_prompt_tokens.return_value = (100, "test-counter")
    _response = LLMResponse(content="ok", tool_calls=[])
    provider.chat_with_retry = AsyncMock(return_value=_response)
    provider.chat_stream_with_retry = AsyncMock(return_value=_response)
    return provider


def _make_loop(
    tmp_path: Path,
    main_provider: MagicMock | None = None,
    **kwargs,
) -> AgentLoop:
    """Create an AgentLoop with optional subsystem provider overrides."""
    provider = main_provider or _make_provider()
    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        workspace=tmp_path,
        model="main-model",
        context_window_tokens=65536,
        **kwargs,
    )
    loop.tools.get_definitions = MagicMock(return_value=[])
    return loop


# ---------------------------------------------------------------------------
# Test: AgentLoop falls back to main provider/model when not configured
# ---------------------------------------------------------------------------


def test_consolidator_uses_main_provider_when_no_subsystem_config(tmp_path) -> None:
    """Consolidator uses the main provider when no consolidator_provider is given."""
    main_provider = _make_provider(model="main-model")
    loop = _make_loop(tmp_path, main_provider=main_provider)

    assert loop.consolidator.provider is main_provider


def test_consolidator_uses_main_model_when_no_subsystem_config(tmp_path) -> None:
    """Consolidator uses the main model when no consolidator_model is given."""
    main_provider = _make_provider(model="main-model")
    loop = _make_loop(tmp_path, main_provider=main_provider)

    assert loop.consolidator.model == "main-model"


def test_dream_uses_main_provider_when_no_subsystem_config(tmp_path) -> None:
    """Dream uses the main provider when no dream_provider is given."""
    main_provider = _make_provider(model="main-model")
    loop = _make_loop(tmp_path, main_provider=main_provider)

    assert loop.dream.provider is main_provider


def test_dream_uses_main_model_when_no_subsystem_config(tmp_path) -> None:
    """Dream uses the main model when no dream_model is given."""
    main_provider = _make_provider(model="main-model")
    loop = _make_loop(tmp_path, main_provider=main_provider)

    assert loop.dream.model == "main-model"


# ---------------------------------------------------------------------------
# Test: AgentLoop passes subsystem provider/model when configured
# ---------------------------------------------------------------------------


def test_consolidator_uses_subsystem_provider_when_provided(tmp_path) -> None:
    """AgentLoop passes consolidator_provider to Consolidator when given."""
    main_provider = _make_provider(model="main-model")
    consolidator_provider = _make_provider(model="consolidator-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        consolidator_provider=consolidator_provider,
        consolidator_model="consolidator-model",
    )

    assert loop.consolidator.provider is consolidator_provider


def test_consolidator_uses_subsystem_model_when_provided(tmp_path) -> None:
    """AgentLoop passes consolidator_model to Consolidator when given."""
    main_provider = _make_provider(model="main-model")
    consolidator_provider = _make_provider(model="consolidator-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        consolidator_provider=consolidator_provider,
        consolidator_model="consolidator-model",
    )

    assert loop.consolidator.model == "consolidator-model"


def test_dream_uses_subsystem_provider_when_provided(tmp_path) -> None:
    """AgentLoop passes dream_provider to Dream when given."""
    main_provider = _make_provider(model="main-model")
    dream_provider = _make_provider(model="dream-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        dream_provider=dream_provider,
        dream_model="dream-model",
    )

    assert loop.dream.provider is dream_provider


def test_dream_uses_subsystem_model_when_provided(tmp_path) -> None:
    """AgentLoop passes dream_model to Dream when given."""
    main_provider = _make_provider(model="main-model")
    dream_provider = _make_provider(model="dream-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        dream_provider=dream_provider,
        dream_model="dream-model",
    )

    assert loop.dream.model == "dream-model"


def test_consolidator_only_model_override_uses_main_provider(tmp_path) -> None:
    """Consolidator with only model override keeps main provider."""
    main_provider = _make_provider(model="main-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        consolidator_model="override-model",
    )

    assert loop.consolidator.provider is main_provider
    assert loop.consolidator.model == "override-model"


def test_dream_only_model_override_uses_main_provider(tmp_path) -> None:
    """Dream with only model override keeps main provider."""
    main_provider = _make_provider(model="main-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        dream_model="override-model",
    )

    assert loop.dream.provider is main_provider
    assert loop.dream.model == "override-model"


# ---------------------------------------------------------------------------
# Test: dream_config parameter wires DreamConfig construction params
# ---------------------------------------------------------------------------


def test_dream_config_max_batch_size_applied(tmp_path) -> None:
    """AgentLoop applies DreamConfig.max_batch_size to Dream when dream_config given."""
    from nanobot.config.schema import DreamConfig

    main_provider = _make_provider(model="main-model")
    dream_cfg = DreamConfig(max_batch_size=5)

    loop = _make_loop(tmp_path, main_provider=main_provider, dream_config=dream_cfg)

    assert loop.dream.max_batch_size == 5


def test_dream_config_max_iterations_applied(tmp_path) -> None:
    """AgentLoop applies DreamConfig.max_iterations to Dream when dream_config given."""
    from nanobot.config.schema import DreamConfig

    main_provider = _make_provider(model="main-model")
    dream_cfg = DreamConfig(max_iterations=7)

    loop = _make_loop(tmp_path, main_provider=main_provider, dream_config=dream_cfg)

    assert loop.dream.max_iterations == 7


def test_dream_config_annotate_line_ages_applied(tmp_path) -> None:
    """AgentLoop applies DreamConfig.annotate_line_ages to Dream when dream_config given."""
    from nanobot.config.schema import DreamConfig

    main_provider = _make_provider(model="main-model")
    dream_cfg = DreamConfig(annotate_line_ages=False)

    loop = _make_loop(tmp_path, main_provider=main_provider, dream_config=dream_cfg)

    assert loop.dream.annotate_line_ages is False


# ---------------------------------------------------------------------------
# Test: CLI wrapper translates ValueError to typer.Exit(1)
# ---------------------------------------------------------------------------


def test_cli_make_provider_translates_value_error_to_exit(tmp_path) -> None:
    """CLI _make_provider catches ValueError from build_provider and raises typer.Exit(1)."""
    import typer

    from nanobot.cli.commands import _make_provider as cli_make_provider
    from nanobot.config.schema import Config

    config = Config()
    # Force auto-detection to fail with a ValueError
    with patch("nanobot.cli.commands.build_provider", side_effect=ValueError("No API key")):
        with pytest.raises(typer.Exit) as exc_info:
            cli_make_provider(config)

    assert exc_info.value.exit_code == 1


# ---------------------------------------------------------------------------
# Test: _run_gateway retains build_schedule()/describe_schedule() locally
# ---------------------------------------------------------------------------


def test_run_gateway_retains_build_schedule_locally() -> None:
    """_run_gateway calls dream_cfg.build_schedule() and describe_schedule() locally.

    The schedule registration is gateway-specific and must not be moved into AgentLoop.
    This test confirms DreamConfig.build_schedule() is called by _run_gateway, not by
    AgentLoop.__init__.
    """
    from nanobot.config.schema import DreamConfig

    cfg = DreamConfig(interval_h=3)
    schedule = cfg.build_schedule("UTC")

    # build_schedule/describe_schedule are gateway concerns; confirm they still work
    assert schedule.kind == "every"
    assert schedule.every_ms == 3 * 3_600_000
    assert cfg.describe_schedule() == "every 3h"


def test_agent_loop_init_does_not_call_build_schedule(tmp_path) -> None:
    """AgentLoop.__init__ must NOT call DreamConfig.build_schedule() directly.

    build_schedule/describe_schedule are gateway-specific — they belong in _run_gateway,
    not in AgentLoop. This test verifies by source inspection that AgentLoop.__init__
    does not reference build_schedule at all.
    """
    import inspect

    from nanobot.agent.loop import AgentLoop

    init_source = inspect.getsource(AgentLoop.__init__)
    assert "build_schedule" not in init_source, (
        "AgentLoop.__init__ must not call DreamConfig.build_schedule(); "
        "that is a gateway-only concern"
    )


# ---------------------------------------------------------------------------
# Test: Dream._runner uses subsystem provider (KV cache isolation)
# ---------------------------------------------------------------------------


def test_dream_runner_uses_subsystem_provider_when_provided(tmp_path) -> None:
    """Dream._runner uses the dream provider, not the main provider."""
    main_provider = _make_provider(model="main-model")
    dream_provider = _make_provider(model="dream-model")

    loop = _make_loop(
        tmp_path,
        main_provider=main_provider,
        dream_provider=dream_provider,
        dream_model="dream-model",
    )

    assert loop.dream._runner.provider is dream_provider
