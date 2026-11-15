"""Demo 5 · Long context: hide one line in a long log and ask for it back, at several sizes and depths.

Bigger windows need more memory. The defaults stay well inside 32 GB; raise --sizes carefully.

    uv run demos/05_long_context.py
    uv run demos/05_long_context.py --sizes 8000,64000 --depths 0.5
"""

import argparse

from nemolab import haystack
from nemolab.show import connect, table, title

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--sizes", default="4000,16000,32000", help="approximate prompt sizes in tokens")
parser.add_argument("--depths", default="0.1,0.5,0.9", help="where the needle goes: 0 is the start, 1 the end")
args = parser.parse_args()

llm = connect()
rows = []
for size in [int(s) for s in args.sizes.split(",")]:
    for depth in [float(d) for d in args.depths.split(",")]:
        hay = haystack.make(size, depth)
        messages = [
            {"role": "system", "content": "Answer from the log only. Reply with the code and nothing else."},
            {"role": "user", "content": f"{hay.text}\n\n{hay.question}"},
        ]
        # The window must hold the whole prompt plus the answer, or Ollama silently drops the start of the prompt.
        reply = llm.chat(
            messages, think=False, options={"num_ctx": int(size * 1.3) + 1024, "temperature": 0, "num_predict": 64}
        )
        ok = haystack.found(hay, reply.content)
        rows.append(
            [
                size,
                depth,
                reply.prompt_tokens,
                "found" if ok else "MISSED",
                reply.content.strip()[:24],
                f"{reply.prefill_per_second:.0f}",
                f"{reply.wall_seconds:.1f}",
            ]
        )
        print(".", end="", flush=True)

title("Needle in a haystack")
print(table(["target", "depth", "prompt tokens", "result", "reply", "prefill tok/s", "s"], rows))
