"""Demo 1 · Hello, Nemotron: stream the reasoning and the answer, then show the speed.

uv run demos/01_hello.py
uv run demos/01_hello.py "Explain a Bloom filter to a new engineer" --no-think
"""

import argparse

from nemolab.show import bold, connect, dim

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "prompt", nargs="?", default="In three sentences: why do database indexes speed up reads but slow down writes?"
)
parser.add_argument("--no-think", action="store_true", help="answer straight away, without a reasoning trace")
args = parser.parse_args()

llm = connect()
print(bold("\nYou: ") + args.prompt + "\n")

section = None
for kind, text in llm.stream([{"role": "user", "content": args.prompt}], think=not args.no_think):
    if kind != section:
        section = kind
        print(bold("\n[reasoning]\n") if kind == "thinking" else bold("\n\n[answer]\n"), end="")
    print(dim(text) if kind == "thinking" else text, end="", flush=True)

r = llm.last
print(
    "\n\n"
    + dim(
        f"{r.prompt_tokens} prompt tokens read at {r.prefill_per_second:.0f} tok/s · "
        f"{r.output_tokens} tokens written at {r.tokens_per_second:.1f} tok/s · "
        f"reasoning {len(r.thinking.split())} words · {r.wall_seconds:.1f} s in total"
    )
)
