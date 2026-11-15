"""Structured output: ask for JSON that matches a Pydantic model, validate it, retry once with the error."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

T = TypeVar("T", bound=BaseModel)


class Ticket(BaseModel):
    customer_name: str = Field(description="The person who wrote the email")
    product: str = Field(description="The product the email is about, as named in the email")
    severity: Literal["low", "medium", "high", "urgent"]
    order_id: str | None = Field(description="Order number if one is given, otherwise null")
    wants_refund: bool
    summary: str = Field(description="One sentence, under 20 words")


class ExtractionFailed(RuntimeError):
    pass


@dataclass
class Extracted(Generic[T]):
    value: T
    attempts: int
    mode: str  # "schema": decoding constrained by Ollama; "prompt": schema in the prompt, JSON parsed from the reply


def _unsupported(error: Exception) -> bool:
    """Ollama answers 501 when a model build can't do constrained decoding."""
    return getattr(error, "status_code", None) == 501


def json_object(text: str) -> str:
    """The outermost {...} in a reply, so stray prose or a ```json fence doesn't break parsing."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def extract(
    llm: Any, text: str, model: type[T], *, instructions: str = "", retries: int = 1, mode: str = "auto"
) -> Extracted[T]:
    """Parse `text` into `model`. "auto" tries constrained decoding and falls back to the prompt when it's unavailable."""
    schema = model.model_json_schema()
    system = "Extract the fields from the user's text. Reply with JSON only. " + instructions

    def prompt_messages() -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": f"{system}\nThe JSON must match this JSON Schema:\n{json.dumps(schema)}"},
            {"role": "user", "content": text},
        ]

    use = "prompt" if mode == "prompt" else "schema"
    messages = (
        prompt_messages()
        if use == "prompt"
        else [{"role": "system", "content": system}, {"role": "user", "content": text}]
    )
    attempt = 0
    while attempt <= retries:
        attempt += 1
        try:
            # Constrained or not, we validate: a schema can't express everything, and the prompt mode guarantees nothing.
            reply = llm.chat(
                messages, format=schema if use == "schema" else None, think=False, options={"temperature": 0}
            )
        except Exception as error:
            if use == "schema" and mode == "auto" and _unsupported(error):
                use, messages, attempt = "prompt", prompt_messages(), 0
                continue
            raise
        try:
            return Extracted(model.model_validate_json(json_object(reply.content)), attempt, use)
        except ValidationError as error:
            messages += [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": f"That JSON is invalid:\n{error}\nReply with corrected JSON only."},
            ]
    raise ExtractionFailed(f"no valid {model.__name__} after {retries + 1} attempts")


def field_accuracy(got: BaseModel, expected: dict[str, Any], fields: list[str]) -> dict[str, bool]:
    """Exact match per field, case-insensitive for strings. Free-text fields are left out on purpose."""

    def norm(value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    return {f: norm(getattr(got, f)) == norm(expected[f]) for f in fields}
