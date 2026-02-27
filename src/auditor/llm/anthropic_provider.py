"""
Anthropic (Claude) LLM provider.
Wraps langchain_anthropic.ChatAnthropic with production settings.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel


class AnthropicProvider:
    """
    LLM provider using Anthropic's Claude models via LangChain.

    Temperature is set to 0 for deterministic, reproducible audit outputs.
    Max tokens set high enough for structured audit reports.
    """

    def __init__(self, api_key: str, model: str = "claude-opus-4-6") -> None:
        self._model = model
        self._api_key = api_key
        self._chat_model: BaseChatModel | None = None

    def get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            from langchain_anthropic import ChatAnthropic

            self._chat_model = ChatAnthropic(
                model=self._model,
                anthropic_api_key=self._api_key,  # type: ignore[arg-type]
                temperature=0,
                max_tokens=4096,
                timeout=120,
            )
        return self._chat_model

    def get_model_name(self) -> str:
        return self._model
