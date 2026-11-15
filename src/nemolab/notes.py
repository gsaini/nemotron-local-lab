"""Ask questions about a folder of Markdown notes: BM25 search, then an answer that cites its sources."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STOP = set(
    "a an and are as at be but by can do does for from has have how i if in is it its of on or so that the their them"
    " then there these this to was we what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w for w in words if w not in STOP]


@dataclass(frozen=True)
class Chunk:
    source: str  # "file.md › Heading"
    text: str


def chunk_markdown(path: Path, root: Path, max_chars: int = 1500) -> list[Chunk]:
    """Split on headings, then on blank lines if a section is still too long."""
    name = str(path.relative_to(root))
    chunks: list[Chunk] = []
    heading, buffer = "", []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        while body:
            piece, body = _split(body, max_chars)
            chunks.append(Chunk(f"{name} › {heading}" if heading else name, piece))

    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("#"):
            flush()
            heading, buffer = line.lstrip("#").strip(), []
        else:
            buffer.append(line)
    flush()
    return chunks


def _split(text: str, limit: int) -> tuple[str, str]:
    if len(text) <= limit:
        return text, ""
    cut = text.rfind("\n\n", 0, limit)
    cut = cut if cut > limit // 3 else limit
    return text[:cut].strip(), text[cut:].strip()


class Index:
    """Okapi BM25 over chunks. No embedding model needed, so nothing else to download."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.source + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths) if chunks else 0
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_folder(cls, root: Path) -> Index:
        root = root.expanduser().resolve()
        return cls([c for p in sorted(root.rglob("*.md")) for c in chunk_markdown(p, root)])

    def search(self, query: str, k: int = 5) -> list[tuple[float, Chunk]]:
        terms = tokenize(query)
        scored = []
        for doc, length, chunk in zip(self.docs, self.lengths, self.chunks, strict=True):
            score = 0.0
            for t in terms:
                if t in doc:
                    tf = doc[t]
                    score += (
                        self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg))
                    )
            if score > 0:
                scored.append((score, chunk))
        return sorted(scored, key=lambda s: -s[0])[:k]


SYSTEM = (
    "Answer the question using only the numbered sources. Cite every claim like [1] or [2][3]. "
    "If the sources don't contain the answer, say so plainly instead of guessing."
)


def build_prompt(question: str, hits: list[tuple[float, Chunk]]) -> list[dict[str, Any]]:
    sources = "\n\n".join(f"[{i}] ({c.source})\n{c.text}" for i, (_, c) in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
    ]


def citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    """(valid citations used, citation numbers that point at no source)."""
    # Nemotron often writes 【1】 (full-width brackets) instead of [1]; both count.
    cited = sorted({int(n) for n in re.findall(r"[\[【](\d+)[\]】]", answer)})
    return [n for n in cited if 1 <= n <= n_sources], [n for n in cited if not 1 <= n <= n_sources]
