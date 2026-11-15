"""Demo 3 · A tool-calling agent: Nemotron reads invoice files and adds them up with a calculator tool.

The answer needs four files, line-item arithmetic and a part payment, so guessing doesn't work.
Expected: 4175.75 still owed, and Globex owes the most (2075.00).

    uv run demos/03_tool_agent.py
    uv run demos/03_tool_agent.py --folder ~/some/folder "Which file mentions Kafka?"
"""

import argparse
from pathlib import Path

from nemolab.agent import Folder, Step, file_tools, run_agent
from nemolab.show import bold, connect, dim

ROOT = Path(__file__).resolve().parents[1]
TASK = "How much money is still owed across all the invoices, after payments received? Which customer owes the most?"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("task", nargs="?", default=TASK)
parser.add_argument("--folder", type=Path, default=ROOT / "data" / "invoices")
parser.add_argument("--no-think", action="store_true")
args = parser.parse_args()

llm = connect()
schemas, functions = file_tools(Folder(args.folder.expanduser()))


def show(step: Step) -> None:
    if step.reply.thinking:
        print(dim("  thinks: " + " ".join(step.reply.thinking.split())[:160] + "…"))
    for name, arguments, output in step.results:
        print(
            f"  {bold(name)}({', '.join(f'{k}={v!r}' for k, v in arguments.items())}) → {dim(output[:90].replace(chr(10), ' '))}"
        )


print(bold("\nTask: ") + args.task + "\n")
result = run_agent(llm, args.task, schemas, functions, think=not args.no_think, on_step=show)
print(bold("\nAnswer\n") + (result.answer or "(stopped after too many steps)"))
print(dim(f"\n{len(result.steps)} model calls, {len(result.tool_calls)} tool calls"))
