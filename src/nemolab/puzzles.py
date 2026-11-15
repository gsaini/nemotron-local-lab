"""Short puzzles with one checkable answer, for comparing reasoning on and off."""

from __future__ import annotations

import re
from dataclasses import dataclass

INSTRUCTION = "Answer the question. End your reply with one line of the form `ANSWER: <answer>` and nothing after it."


@dataclass(frozen=True)
class Puzzle:
    name: str
    question: str
    answer: str  # a number, or a single lowercase word


PUZZLES = [
    Puzzle(
        "bat-and-ball",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost, in cents?",
        "5",
    ),
    Puzzle("letter-count", "How many times does the letter r appear in the words 'strawberry raspberry'?", "6"),
    Puzzle(
        "widgets",
        "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets?",
        "5",
    ),
    Puzzle("arithmetic", "What is 17 * 24 - 13?", "395"),
    Puzzle(
        "ordering",
        "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is the second youngest? Answer with the name only.",
        "bob",
    ),
    Puzzle(
        "snail",
        "A snail is at the bottom of a 10 m well. Each day it climbs 3 m and each night it slips back 2 m. On which day does it first reach the top?",
        "8",
    ),
    Puzzle("median", "What is the median of 12, 3, 45, 7, 19, 3, 28?", "12"),
    Puzzle(
        "sisters", "I am a boy with 3 brothers. Each of my brothers has 2 sisters. How many sisters do I have?", "2"
    ),
]


def final_answer(text: str) -> str:
    """The value after the last `ANSWER:`, normalised: a bare number, or one lowercase word."""
    matches = re.findall(r"ANSWER:\s*(.+)", text, flags=re.IGNORECASE)
    if not matches:
        return ""
    raw = matches[-1].strip().strip("`*.").lower()
    number = re.search(r"-?\d+(?:\.\d+)?", raw.replace(",", ""))
    if number:
        value = float(number.group())
        return str(int(value)) if value.is_integer() else str(value)
    word = re.search(r"[a-z]+", raw)
    return word.group() if word else raw


def is_correct(puzzle: Puzzle, text: str) -> bool:
    return final_answer(text) == puzzle.answer
