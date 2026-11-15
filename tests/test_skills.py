import json
from pathlib import Path

import pytest

from nemolab import haystack
from nemolab.agent import Folder, calculate, file_tools, run_agent
from nemolab.extract import ExtractionFailed, Ticket, extract, field_accuracy
from nemolab.fake import FakeLLM
from nemolab.llm import Reply, ToolCall
from nemolab.notes import Index, build_prompt, citations
from nemolab.puzzles import PUZZLES, final_answer, is_correct
from nemolab.review import Review, matches, review

DATA = Path(__file__).resolve().parents[1] / "data"


# puzzles ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [("so... ANSWER: 5 cents", "5"), ("ANSWER: **Bob**.", "bob"), ("ANSWER: 1,240.50", "1240.5"), ("no marker", "")],
)
def test_final_answer_normalises(text, value):
    assert final_answer(text) == value


def test_last_answer_line_wins():
    assert is_correct(PUZZLES[0], "ANSWER: 10\nwait, that's wrong.\nANSWER: 5")


def test_puzzle_names_are_unique():
    assert len({p.name for p in PUZZLES}) == len(PUZZLES)


# tools and the agent loop --------------------------------------------------------------------


def test_calculate_does_arithmetic_and_nothing_else():
    assert calculate("12*45.50 + 3*120 + 334.50") == 1240.5
    for bad in ["__import__('os')", "open('x')", "2**10**10", "True + 1"]:
        with pytest.raises(ValueError):
            calculate(bad)


def test_folder_cannot_escape(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    folder = Folder(tmp_path)
    assert folder.list_files() == ["a.txt"] and folder.read_file("a.txt") == "hi"
    with pytest.raises(ValueError):
        folder.read_file("../../etc/passwd")


def test_invoice_data_adds_up_to_the_documented_answer():
    owed = calculate("12*45.50 + 3*120 + 334.50") + calculate("25*98 + 5*125") + calculate("4*199 + 64.25") - 1000
    assert owed == 4175.75


def test_agent_runs_tools_and_feeds_back_errors():
    schemas, functions = file_tools(Folder(DATA / "invoices"))
    llm = FakeLLM(
        Reply("", tool_calls=[ToolCall("list_files", {}), ToolCall("read_file", {"name": "../secrets"})]),
        Reply("", tool_calls=[ToolCall("calculate", {"expression": "1240.5 + 3075 + 860.25 - 1000"})]),
        Reply("4175.75 is still owed; Globex owes the most."),
    )
    result = run_agent(llm, "how much?", schemas, functions)
    assert result.stopped == "answered" and "4175.75" in result.answer
    assert result.tool_calls == ["list_files", "read_file", "calculate"]
    assert result.steps[0].results[1][2].startswith("ERROR")
    sent_back = llm.calls[2]["messages"]
    assert [m["role"] for m in sent_back] == ["system", "user", "assistant", "tool", "tool", "assistant", "tool"]
    assert sent_back[-1]["content"] == "4175.75"


def test_agent_gives_up_after_max_steps():
    loop = Reply("", tool_calls=[ToolCall("list_files", {})])
    schemas, functions = file_tools(Folder(DATA / "invoices"))
    result = run_agent(FakeLLM(*[loop] * 3), "x", schemas, functions, max_steps=3)
    assert result.stopped == "max_steps" and result.answer == ""


# structured output ---------------------------------------------------------------------------

GOOD = json.dumps(
    {
        "customer_name": "Mei",
        "product": "Pocket Scanner",
        "severity": "low",
        "order_id": None,
        "wants_refund": False,
        "summary": "Wants PDF export.",
    }
)


def test_extract_retries_with_the_validation_error():
    llm = FakeLLM(Reply('{"customer_name": "Mei", "severity": "meh"}'), Reply(GOOD))
    result = extract(llm, "email", Ticket)
    assert (result.attempts, result.mode, result.value.product) == (2, "schema", "Pocket Scanner")
    assert llm.calls[0]["format"] == Ticket.model_json_schema() and llm.calls[0]["think"] is False
    assert "invalid" in llm.calls[1]["messages"][-1]["content"]


class Unsupported(Exception):
    status_code = 501


def test_extract_falls_back_to_the_prompt_when_constrained_output_is_unavailable():
    def refuse(messages, kwargs):
        raise Unsupported("structured output is unavailable")

    llm = FakeLLM(refuse, Reply("Sure! ```json\n" + GOOD + "\n```"))
    result = extract(llm, "email", Ticket)
    assert (result.attempts, result.mode, result.value.customer_name) == (1, "prompt", "Mei")
    assert llm.calls[1]["format"] is None and '"severity"' in llm.calls[1]["messages"][0]["content"]


def test_extract_does_not_hide_other_errors():
    def broken(messages, kwargs):
        raise ConnectionError("ollama is down")

    with pytest.raises(ConnectionError):
        extract(FakeLLM(broken), "email", Ticket)


def test_extract_gives_up():
    with pytest.raises(ExtractionFailed):
        extract(FakeLLM(Reply("nope"), Reply("still nope")), "email", Ticket)


def test_expected_labels_cover_every_email():
    expected = json.loads((DATA / "emails" / "expected.json").read_text())
    assert sorted(expected) == sorted(p.name for p in (DATA / "emails").glob("*.txt"))
    ticket = Ticket.model_validate_json(GOOD)
    assert all(
        field_accuracy(
            ticket, expected["03.txt"], ["customer_name", "product", "severity", "order_id", "wants_refund"]
        ).values()
    )


# long context --------------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [0.0, 0.5, 1.0])
def test_haystack_size_and_needle_position(depth):
    hay = haystack.make(4000, depth)
    assert 3800 <= len(hay.text) / haystack.CHARS_PER_TOKEN <= 4200
    position = hay.text.index(hay.needle) / len(hay.text)
    assert abs(position - depth) < 0.05
    assert hay.text.count(hay.answer) == 1
    assert haystack.found(hay, f"The code is {hay.answer.lower()}.") and not haystack.found(hay, "I don't know")


def test_haystack_is_deterministic():
    assert haystack.make(1000, 0.3) == haystack.make(1000, 0.3)


# notes ---------------------------------------------------------------------------------------


def test_bm25_finds_the_right_section():
    index = Index.from_folder(DATA / "notes")
    assert index.search("Can I deploy on a Friday?", k=1)[0][1].source == "deploys.md › When"
    assert index.search("on-call pay paged nights", k=1)[0][1].source == "on-call.md › Pay"
    assert index.search("zebra quantum", k=3) == []


def test_prompt_numbers_sources_and_citations_are_checked():
    hits = Index.from_folder(DATA / "notes").search("hotel euros London", k=2)
    prompt = build_prompt("hotel?", hits)
    assert "[1] (expenses.md › Travel)" in prompt[1]["content"] and "[2]" in prompt[1]["content"]
    assert citations("220 euros [1], trains [2][7].", 2) == ([1, 2], [7])
    assert citations("400 euros.【1】", 2) == ([1], [])


# code review ---------------------------------------------------------------------------------


def test_review_is_structured_and_scored_against_planted_bugs():
    findings = {
        "findings": [
            {
                "file": "app/users.py",
                "line": 5,
                "severity": "security",
                "issue": "SQL injection",
                "fix": "Use a parameter.",
            },
            {"file": "app/users.py", "line": 12, "severity": "bug", "issue": "Off by one", "fix": "Use number - 1."},
        ]
    }
    llm = FakeLLM(Reply(json.dumps(findings)))
    result = review(llm, (DATA / "review" / "sample.diff").read_text()).value
    assert isinstance(result, Review) and llm.calls[0]["format"] == Review.model_json_schema()
    planted = json.loads((DATA / "review" / "planted.json").read_text())
    assert [matches(result.findings, p["file"], p["line"]) for p in planted] == [True, True, False, False]


def test_planted_line_numbers_match_the_diff():
    lines = [
        line[1:]
        for line in (DATA / "review" / "sample.diff").read_text().splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    assert (
        'f"SELECT' in lines[4] and "number * size" in lines[10] and "except" in lines[18] and "len(values)" in lines[23]
    )
