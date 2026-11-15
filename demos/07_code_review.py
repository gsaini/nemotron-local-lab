"""Demo 7 · Code review: a diff in, structured findings out, scored against four planted bugs.

uv run demos/07_code_review.py                       # the sample diff with planted bugs
git -C ~/some/repo diff | uv run demos/07_code_review.py -   # your own change
"""

import argparse
import json
import sys
from pathlib import Path

from nemolab.review import matches, review
from nemolab.show import connect, table, title

DATA = Path(__file__).resolve().parents[1] / "data" / "review"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("diff", nargs="?", default=str(DATA / "sample.diff"), help="a diff file, or - for stdin")
args = parser.parse_args()

diff = sys.stdin.read() if args.diff == "-" else Path(args.diff).read_text()
llm = connect()
extracted = review(llm, diff)
result = extracted.value
print(f"attempts: {extracted.attempts}, mode: {extracted.mode}")

title("Findings")
print(
    table(
        ["file:line", "severity", "issue", "fix"],
        [[f"{f.file}:{f.line}", f.severity, f.issue, f.fix] for f in result.findings],
    )
)

if args.diff == str(DATA / "sample.diff"):
    planted = json.loads((DATA / "planted.json").read_text())
    hits = [matches(result.findings, p["file"], p["line"]) for p in planted]
    title("Planted bugs")
    print(
        table(
            ["line", "found", "bug"],
            [[p["line"], "yes" if h else "no", p["bug"]] for p, h in zip(planted, hits, strict=True)],
        )
    )
    print(f"\n{sum(hits)}/{len(planted)} planted bugs found, {len(result.findings)} findings in total.")
