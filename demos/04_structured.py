"""Demo 4 · Structured extraction: messy support emails in, validated `Ticket` objects out.

Ollama constrains the output to the JSON schema of a Pydantic model; we validate and score field by field.

    uv run demos/04_structured.py
"""

import json
from pathlib import Path

from nemolab.extract import Ticket, extract, field_accuracy
from nemolab.show import connect, table, title

DATA = Path(__file__).resolve().parents[1] / "data" / "emails"
FIELDS = ["customer_name", "product", "severity", "order_id", "wants_refund"]

llm = connect()
expected = json.loads((DATA / "expected.json").read_text())
rows, right, total = [], 0, 0

for name, truth in expected.items():
    result = extract(llm, (DATA / name).read_text(), Ticket)
    ticket = result.value
    print(f"\n{name} (attempts: {result.attempts}, mode: {result.mode})\n{ticket.model_dump_json(indent=2)}")
    marks = field_accuracy(ticket, truth, FIELDS)
    right += sum(marks.values())
    total += len(marks)
    rows.append([name] + ["ok" if marks[f] else f"got {getattr(ticket, f)!r}" for f in FIELDS])

title("Field by field against data/emails/expected.json")
print(table(["email", *FIELDS], rows))
print(f"\n{right}/{total} fields match. Severity is a judgment call, so read those misses before calling them wrong.")
