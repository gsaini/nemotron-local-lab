"""A scripted stand-in for `LLM`, used by the tests so they run without Ollama."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from .llm import Reply

Step = Reply | Callable[[list[dict[str, Any]], dict[str, Any]], Reply]


class FakeLLM:
    model = "fake"
    num_ctx = 0

    def __init__(self, *script: Step):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def check(self) -> None:
        pass

    def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> Reply:
        messages = [dict(m) for m in messages]
        self.calls.append({"messages": messages, **kwargs})
        if not self.script:
            raise AssertionError("FakeLLM ran out of scripted replies")
        step = self.script.pop(0)
        return step(messages, kwargs) if callable(step) else step

    def stream(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> Iterator[tuple[str, str]]:
        reply = self.chat(messages, **kwargs)
        self.last = reply
        if reply.thinking:
            yield "thinking", reply.thinking
        yield "content", reply.content
