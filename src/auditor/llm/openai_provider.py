"""
OpenAI (GPT-4o) LLM provider.
Wraps langchain_openai.ChatOpenAI with production settings.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel


class OpenAIProvider:
    """
    LLM provider using OpenAI's GPT-4o model via LangChain.
    Mirrors the AnthropicProvider interface exactly for seamless switching.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o") -> None:
        self._model = model
        self._api_key = api_key
        self._chat_model: BaseChatModel | None = None

    def get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            from langchain_openai import ChatOpenAI

            self._chat_model = ChatOpenAI(
                model=self._model,
                openai_api_key=self._api_key,  # type: ignore[arg-type]
                temperature=0,
                max_tokens=4096,
                timeout=120,
                max_retries=3,
            )
        return self._chat_model

    def get_model_name(self) -> str:
        return self._model
