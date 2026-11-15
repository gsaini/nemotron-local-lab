"""Demo 2 · Reasoning on vs off: the same eight puzzles, scored, with the cost of thinking.

Nemotron 3 Nano can answer directly or reason first. This shows what reasoning buys and what it costs.

    uv run demos/02_think_toggle.py
    uv run demos/02_think_toggle.py --only snail,sisters
"""

import argparse

from nemolab.puzzles import INSTRUCTION, PUZZLES, final_answer, is_correct
from nemolab.show import connect, table, title

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--only", help="comma-separated puzzle names")
args = parser.parse_args()

puzzles = [p for p in PUZZLES if not args.only or p.name in args.only.split(",")]
llm = connect()
rows, totals = [], {True: [0, 0, 0.0], False: [0, 0, 0.0]}  # correct, tokens, seconds

for puzzle in puzzles:
    row = [puzzle.name, puzzle.answer]
    for think in (False, True):
        messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": puzzle.question}]
        reply = llm.chat(messages, think=think, options={"temperature": 0})
        ok = is_correct(puzzle, reply.content)
        totals[think][0] += ok
        totals[think][1] += reply.output_tokens
        totals[think][2] += reply.wall_seconds
        row += [
            f"{'pass' if ok else 'FAIL'} ({final_answer(reply.content) or '?'})",
            reply.output_tokens,
            f"{reply.wall_seconds:.1f}",
        ]
    rows.append(row)
    print(".", end="", flush=True)

title("Reasoning off vs on")
print(table(["puzzle", "expected", "off", "tokens", "s", "on", "tokens", "s"], rows))
n = len(puzzles)
for think in (False, True):
    correct, tokens, seconds = totals[think]
    print(f"\nreasoning {'on ' if think else 'off'}: {correct}/{n} correct, {tokens} tokens, {seconds:.0f} s")
