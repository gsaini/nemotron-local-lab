"""Demo 6 · Ask your notes: BM25 search over a folder of Markdown, then an answer with citations.

Everything stays on your machine, so it's safe to point at private notes.

    uv run demos/06_ask_notes.py "Can I deploy on a Friday?"
    uv run demos/06_ask_notes.py --dir ~/Documents/Source/whitepapers/notes "What is consistent hashing?"
"""

import argparse
from pathlib import Path

from nemolab.notes import Index, build_prompt, citations
from nemolab.show import bold, connect, dim

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "question", nargs="?", default="How much do I get paid for an on-call week where I was paged on two nights?"
)
parser.add_argument("--dir", type=Path, default=ROOT / "data" / "notes")
parser.add_argument("-k", type=int, default=5, help="how many chunks to send")
parser.add_argument("--no-think", action="store_true", help="answer without a reasoning trace")
args = parser.parse_args()

index = Index.from_folder(args.dir)
hits = index.search(args.question, k=args.k)
print(dim(f"{len(index.chunks)} chunks indexed from {args.dir}"))
for i, (score, chunk) in enumerate(hits, 1):
    print(dim(f"  [{i}] {score:5.2f}  {chunk.source}"))
if not hits:
    raise SystemExit("No chunk matches the question's words. Try different words, or a different --dir.")

llm = connect()
reply = llm.chat(build_prompt(args.question, hits), think=not args.no_think)
used, bad = citations(reply.content, len(hits))
print(bold("\nQ: ") + args.question + bold("\n\nA: ") + reply.content)
print(dim(f"\ncites {used or 'nothing'}" + (f" · cites sources that don't exist: {bad}" if bad else "")))
