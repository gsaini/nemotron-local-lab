"""A thin wrapper around Ollama's chat API that returns one tidy `Reply`.

Every demo talks to the model through `LLM.chat` or `LLM.stream`, so tests can swap in
`nemolab.fake.FakeLLM` and run without a model.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

MODEL = os.environ.get("NEMOTRON_MODEL", "nemotron-3-nano:30b")
# Ollama's own default window is small. Nemotron 3 Nano supports far more, but every extra
# token of window costs memory, so the demos ask for what they need.
NUM_CTX = int(os.environ.get("NEMOTRON_NUM_CTX", "16384"))


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    prompt_seconds: float = 0.0  # time spent reading the prompt (prefill)
    output_seconds: float = 0.0  # time spent writing the answer
    wall_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.output_seconds if self.output_seconds else 0.0

    @property
    def prefill_per_second(self) -> float:
        return self.prompt_tokens / self.prompt_seconds if self.prompt_seconds else 0.0

    def as_message(self) -> dict[str, Any]:
        """The assistant turn to append to the history before sending tool results back."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return message


def _ns(value: int | None) -> float:
    return (value or 0) / 1e9


def to_reply(
    response: Any, wall_seconds: float = 0.0, content: str | None = None, thinking: str | None = None
) -> Reply:
    """Convert an `ollama.ChatResponse` (or the last chunk of a stream) into a `Reply`."""
    message = response.message
    calls = [ToolCall(c.function.name, dict(c.function.arguments or {})) for c in (message.tool_calls or [])]
    return Reply(
        content=(message.content or "") if content is None else content,
        thinking=(message.thinking or "") if thinking is None else thinking,
        tool_calls=calls,
        prompt_tokens=response.prompt_eval_count or 0,
        output_tokens=response.eval_count or 0,
        prompt_seconds=_ns(response.prompt_eval_duration),
        output_seconds=_ns(response.eval_duration),
        wall_seconds=wall_seconds,
    )


class ModelNotReady(RuntimeError):
    pass


class LLM:
    """Nemotron (or any Ollama model) behind one small interface."""

    def __init__(self, model: str = MODEL, *, host: str | None = None, num_ctx: int = NUM_CTX, client: Any = None):
        if client is None:
            import ollama

            client = ollama.Client(host=host)
        self.client = client
        self.model = model
        self.num_ctx = num_ctx

    def check(self) -> None:
        """Fail early with a useful message if Ollama is down or the model isn't pulled."""
        try:
            names = {m.model for m in self.client.list().models}
        except Exception as error:  # connection refused, mostly
            raise ModelNotReady(
                f"Can't reach Ollama ({error}). Start it with `ollama serve` or open the Ollama app."
            ) from error
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names:
            raise ModelNotReady(f"{self.model} isn't downloaded yet. Run: ollama pull {self.model}")

    def _options(self, options: dict[str, Any] | None) -> dict[str, Any]:
        return {"num_ctx": self.num_ctx, **(options or {})}

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        think: bool | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        format: dict[str, Any] | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Reply:
        start = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=list(messages),
            think=think,
            tools=list(tools) if tools else None,
            format=format,
            options=self._options(options),
        )
        return to_reply(response, time.perf_counter() - start)

    def stream(
        self, messages: Sequence[dict[str, Any]], *, think: bool | None = None, options: dict[str, Any] | None = None
    ) -> Iterator[tuple[str, str]]:
        """Yield ("thinking", text) and ("content", text) pieces; the full `Reply` is in `self.last` afterwards."""
        start = time.perf_counter()
        content, thinking, last = [], [], None
        for chunk in self.client.chat(
            model=self.model, messages=list(messages), think=think, stream=True, options=self._options(options)
        ):
            last = chunk
            if chunk.message.thinking:
                thinking.append(chunk.message.thinking)
                yield "thinking", chunk.message.thinking
            if chunk.message.content:
                content.append(chunk.message.content)
                yield "content", chunk.message.content
        if last is not None:
            self.last = to_reply(last, time.perf_counter() - start, "".join(content), "".join(thinking))
