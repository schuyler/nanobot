"""Provider factory — shared LLM provider construction logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nanobot.config.schema import Config
    from nanobot.providers.base import LLMProvider


def build_provider(
    config: "Config",
    *,
    provider_name: str | None = None,
    model: str | None = None,
) -> "LLMProvider":
    """Build an LLM provider from config.

    When *provider_name* is None, uses the main agent's auto-detection logic
    (config.get_provider_name / config.get_provider). When *provider_name* is
    given, looks up the named provider directly via the registry and
    config.providers.

    Note: the *model* parameter is only honoured on the named-provider path
    (when *provider_name* is also given). On the auto-detection path,
    ``defaults.model`` is always used regardless of the *model* argument.

    Attaches GenerationSettings from config.agents.defaults to the returned
    provider.

    Raises ValueError on configuration errors (missing API key, unknown
    provider name, etc.).
    """
    from nanobot.providers.base import GenerationSettings
    from nanobot.providers.registry import find_by_name

    defaults = config.agents.defaults
    effective_model = model or defaults.model

    if provider_name:
        # --- named provider lookup (subsystem path) ---
        spec = find_by_name(provider_name)
        if not spec:
            raise ValueError(
                f"Provider '{provider_name}' not found in registry."
            )
        p = getattr(config.providers, spec.name, None)
    else:
        # --- main agent auto-detection path ---
        effective_model = defaults.model  # main path always uses defaults.model
        pname = config.get_provider_name(effective_model)
        p = config.get_provider(effective_model)
        spec = find_by_name(pname) if pname else None

    backend = spec.backend if spec else "openai_compat"

    # --- validation ---
    if backend == "azure_openai":
        if not p or not p.api_key or not p.api_base:
            raise ValueError(
                "Azure OpenAI requires api_key and api_base in config."
            )
    elif backend == "openai_compat" and not effective_model.startswith("bedrock/"):
        needs_key = not (p and p.api_key)
        exempt = spec and (spec.is_oauth or spec.is_local or spec.is_direct)
        if needs_key and not exempt:
            raise ValueError(
                f"No API key configured for provider '{provider_name or 'auto'}'."
            )

    # --- instantiation by backend ---
    if backend == "openai_codex":
        from nanobot.providers.openai_codex_provider import OpenAICodexProvider

        provider = OpenAICodexProvider(default_model=effective_model)
    elif backend == "github_copilot":
        from nanobot.providers.github_copilot_provider import GitHubCopilotProvider

        provider = GitHubCopilotProvider(default_model=effective_model)
    elif backend == "azure_openai":
        from nanobot.providers.azure_openai_provider import AzureOpenAIProvider

        provider = AzureOpenAIProvider(
            api_key=p.api_key,
            api_base=p.api_base,
            default_model=effective_model,
        )
    elif backend == "anthropic":
        from nanobot.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(
            api_key=p.api_key if p else None,
            api_base=(p.api_base if p and p.api_base else
                      (spec.default_api_base if spec else None)),
            default_model=effective_model,
            extra_headers=p.extra_headers if p else None,
            extra_body=p.extra_body if p else None,
        )
    else:
        from nanobot.providers.openai_compat_provider import OpenAICompatProvider

        provider = OpenAICompatProvider(
            api_key=p.api_key if p else None,
            api_base=(p.api_base if p and p.api_base else
                      (spec.default_api_base if spec else None)),
            default_model=effective_model,
            extra_headers=p.extra_headers if p else None,
            extra_body=p.extra_body if p else None,
            spec=spec,
        )

    # --- attach generation settings ---
    provider.generation = GenerationSettings(
        temperature=defaults.temperature,
        max_tokens=defaults.max_tokens,
        reasoning_effort=defaults.reasoning_effort,
    )
    return provider


def _make_subsystem_provider(
    config: "Config",
    provider_name: str | None,
    model: str | None,
    fallback_provider: "LLMProvider",
    fallback_model: str,
) -> "tuple[LLMProvider, str]":
    """Build a provider for a subsystem (Consolidator or Dream).

    Falls back to the main provider/model when subsystem-specific config is
    absent. When a provider_name is given, delegates to build_provider which
    validates credentials, dispatches by backend, and attaches
    GenerationSettings.

    Raises ValueError on configuration errors.
    """
    if not provider_name:
        return fallback_provider, model or fallback_model

    effective_model = model or fallback_model
    provider = build_provider(config, provider_name=provider_name, model=effective_model)
    return provider, effective_model


def resolve_subsystem_providers(
    config: "Config",
    main_provider: "LLMProvider",
    main_model: str,
) -> dict:
    """Resolve subsystem providers from config for AgentLoop construction.

    For each subsystem (Consolidator, Dream):
    - If subsystem.provider is configured, builds a dedicated provider
      via build_provider.
    - If only subsystem.model is configured, returns None for provider
      and the configured model (caller uses main provider with that model).
    - If neither is configured, returns None for both.

    Always returns ``dream_config`` (the ``DreamConfig`` instance from
    ``config.agents.defaults.dream``).

    Returns a dict with keys: consolidator_provider, consolidator_model,
    dream_provider, dream_model, dream_config.

    Raises ValueError if a configured provider name is invalid.
    """
    defaults = config.agents.defaults

    cons_provider, cons_model = None, None
    if defaults.consolidator.provider:
        cons_provider, cons_model = _make_subsystem_provider(
            config, defaults.consolidator.provider,
            defaults.consolidator.model, main_provider, main_model,
        )
    elif defaults.consolidator.model:
        cons_model = defaults.consolidator.model

    dream_provider, dream_model = None, None
    if defaults.dream.provider:
        dream_provider, dream_model = _make_subsystem_provider(
            config, defaults.dream.provider,
            defaults.dream.model_override, main_provider, main_model,
        )
    elif defaults.dream.model_override:
        dream_model = defaults.dream.model_override

    return {
        "consolidator_provider": cons_provider,
        "consolidator_model": cons_model,
        "dream_provider": dream_provider,
        "dream_model": dream_model,
        "dream_config": defaults.dream,
    }
