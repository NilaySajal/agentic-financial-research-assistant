"""LLM access. Agents depend on the small ``LLM`` protocol, so tests can swap in a fake."""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    name: str

    async def structured(self, system: str, user: str, schema: type[T]) -> T:
        """Return the model's answer parsed into ``schema``."""
        ...

    async def text(self, system: str, user: str) -> str:
        """Return the model's answer as plain text."""
        ...


def content_to_text(content: Any) -> str:
    """LangChain message content is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


class AnthropicLLM:
    """Claude through langchain-anthropic (tool-use based structured output)."""

    def __init__(self, model: str, api_key: str = "", max_tokens: int = 4000) -> None:
        from langchain_anthropic import ChatAnthropic

        kwargs: dict[str, Any] = {"model": model, "temperature": 0, "max_tokens": max_tokens, "max_retries": 3}
        if api_key:
            kwargs["api_key"] = api_key
        self._model = ChatAnthropic(**kwargs)
        self.name = model

    @staticmethod
    def _messages(system: str, user: str):
        from langchain_core.messages import HumanMessage, SystemMessage

        return [SystemMessage(content=system), HumanMessage(content=user)]

    async def structured(self, system: str, user: str, schema: type[T]) -> T:
        result = await self._model.with_structured_output(schema).ainvoke(self._messages(system, user))
        return result if isinstance(result, schema) else schema.model_validate(result)

    async def text(self, system: str, user: str) -> str:
        message = await self._model.ainvoke(self._messages(system, user))
        return content_to_text(message.content).strip()


def build_llm(settings) -> LLM:
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    return AnthropicLLM(settings.anthropic_model, settings.anthropic_api_key, settings.llm_max_tokens)
