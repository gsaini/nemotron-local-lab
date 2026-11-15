"""Terminal output helpers shared by the demos."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

from .llm import LLM, ModelNotReady

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if _COLOR else text


def bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if _COLOR else text


def title(text: str) -> None:
    print(f"\n{bold(text)}\n{'=' * len(text)}")


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()  # noqa: E731
    return "\n".join([line(cells[0]), "  ".join("-" * w for w in widths)] + [line(r) for r in cells[1:]])


def connect(**kwargs: Any) -> LLM:
    """An LLM that is known to be ready, or a clear message and exit code 2."""
    llm = LLM(**kwargs)
    try:
        llm.check()
    except ModelNotReady as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(dim(f"model: {llm.model}"))
    return llm
