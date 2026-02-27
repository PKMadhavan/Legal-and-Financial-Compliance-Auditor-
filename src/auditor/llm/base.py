"""
Base protocol for LLM providers.
All providers wrap a LangChain BaseChatModel so nodes stay provider-agnostic.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol that all LLM provider implementations must satisfy."""

    def get_chat_model(self) -> BaseChatModel:
        """Return a configured LangChain chat model instance."""
        ...

    def get_model_name(self) -> str:
        """Return the model identifier string (e.g. 'claude-opus-4-6')."""
        ...
