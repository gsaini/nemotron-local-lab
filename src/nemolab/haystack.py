"""Needle in a haystack: hide one fact in a long, boring log and ask for it back."""

from __future__ import annotations

import random
from dataclasses import dataclass

SERVICES = ["auth", "billing", "search", "cart", "email", "images", "reports", "payments"]
EVENTS = [
    "request completed in {ms} ms",
    "cache hit ratio {pct}%",
    "worker {n} heartbeat ok",
    "queue depth {n}",
    "retrying upstream call (attempt {a})",
    "rotated log file",
    "health check passed",
    "connection pool size {n}",
]
CHARS_PER_TOKEN = 4  # rough, good enough to size the prompt; the real count comes back from Ollama


@dataclass(frozen=True)
class Haystack:
    text: str
    needle: str
    question: str
    answer: str
    depth: float


def _line(rng: random.Random, i: int) -> str:
    event = rng.choice(EVENTS).format(
        ms=rng.randint(3, 900), pct=rng.randint(40, 99), n=rng.randint(1, 64), a=rng.randint(1, 4)
    )
    return f"2026-11-14T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z [{rng.choice(SERVICES)}] {event}"


def make(tokens: int, depth: float, seed: int = 7) -> Haystack:
    """A log of about `tokens` tokens with the needle placed `depth` of the way through (0 = start, 1 = end)."""
    rng = random.Random(seed)
    code = f"{rng.randint(1000, 9999)}-{rng.choice(['ALPHA', 'BRAVO', 'DELTA', 'ECHO'])}"
    needle = f"NOTE FROM ON-CALL: the break-glass vault code for this week is {code}."
    lines: list[str] = []
    size = 0
    while size < tokens * CHARS_PER_TOKEN:
        line = _line(rng, len(lines))
        lines.append(line)
        size += len(line) + 1
    lines.insert(round(depth * len(lines)), needle)
    return Haystack("\n".join(lines), needle, "What is the break-glass vault code for this week?", code, depth)


def found(haystack: Haystack, reply: str) -> bool:
    return haystack.answer.lower() in reply.lower()
