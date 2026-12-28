"""Read text from Ollama responses, vision streams and compatible chat APIs."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, Protocol, TypeGuard, TypedDict, overload

import ollama


class ChatBackend(Protocol):
    """Only the text and image chat operations used by the application."""

    @overload
    def chat(
        self, *, model: str, messages: Sequence[Mapping[str, object]], stream: Literal[True]
    ) -> Iterator[object]: ...

    @overload
    def chat(
        self, *, model: str, messages: Sequence[Mapping[str, object]], stream: Literal[False] = False
    ) -> object: ...


def chat_backend() -> ChatBackend:
    return ollama


class ResponseStats(TypedDict):
    total_time: float
    time_to_first_token: float
    tokens: int
    tokens_per_sec: float
    stage_durations: dict[str, float]


def _mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _choices(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, (list, tuple))


def _field(value: object, key: str) -> object:
    if _mapping(value):
        return value.get(key)
    return getattr(value, key, None)


def response_content(chunk: object) -> str | None:
    """Return only visible response content. Metadata and reasoning are not output."""
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, bytes):
        try:
            return chunk.decode("utf-8")
        except UnicodeDecodeError:
            return None

    message = _field(chunk, "message")
    content = _field(message, "content")
    if isinstance(content, str):
        return content
    choices = _field(chunk, "choices")
    delta = _field(choices[0], "delta") if _choices(choices) and choices else _field(chunk, "delta")
    content = _field(delta, "content")
    if isinstance(content, str):
        return content
    for key in ("response", "content", "text", "output", "answer", "reply",
                "generated_text", "completion", "text_output"):
        content = _field(chunk, key)
        if isinstance(content, str):
            return content
    return None
