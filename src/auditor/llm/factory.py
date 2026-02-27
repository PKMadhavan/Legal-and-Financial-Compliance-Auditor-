"""
LLM provider factory.
Reads LLM_PROVIDER from settings and returns the correct provider instance.
Lazy imports prevent errors when optional SDKs are not installed.
"""

from __future__ import annotations

from functools import lru_cache

from auditor.llm.base import LLMProvider


@lru_cache(maxsize=1)
def get_llm_provider(llm_provider: str, api_key: str, model: str) -> LLMProvider:
    """
    Return a cached LLM provider instance.

    Args:
        llm_provider: "anthropic" or "openai"
        api_key: The provider API key (plain string, not SecretStr).
        model: The model identifier string.

    Returns:
        LLMProvider instance.

    Raises:
        ValueError: If llm_provider is not recognized.
    """
    if llm_provider == "anthropic":
        from auditor.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(api_key=api_key, model=model)

    if llm_provider == "openai":
        from auditor.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(api_key=api_key, model=model)

    raise ValueError(
        f"Unknown LLM provider: '{llm_provider}'. Choose 'anthropic' or 'openai'."
    )


def get_llm_provider_from_settings() -> LLMProvider:
    """Convenience function: build provider from the global Settings singleton."""
    from auditor.config import get_settings

    settings = get_settings()

    if settings.llm_provider == "anthropic":
        return get_llm_provider("anthropic", settings.anthropic_api_key_str, settings.anthropic_model)

    return get_llm_provider("openai", settings.openai_api_key_str, settings.openai_model)
