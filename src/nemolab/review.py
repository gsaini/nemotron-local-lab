"""Code review as structured output: a diff in, a list of findings out."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .extract import Extracted, extract


class Finding(BaseModel):
    file: str
    line: int = Field(description="Line number in the new version of the file")
    severity: Literal["bug", "security", "performance", "style"]
    issue: str = Field(description="What is wrong, in one sentence")
    fix: str = Field(description="The change you would make, in one sentence")


class Review(BaseModel):
    findings: list[Finding]


INSTRUCTIONS = (
    "You are reviewing a code change. Report real defects only: bugs, security holes and serious performance problems. "
    "Skip style nits unless there is nothing else. Every finding needs the file and the line number from the diff. "
    "If the change is fine, return an empty list."
)


def review(llm: Any, diff: str) -> Extracted[Review]:
    return extract(llm, diff, Review, instructions=INSTRUCTIONS)


def matches(findings: list[Finding], file: str, line: int, slack: int = 2) -> bool:
    """Did any finding point at roughly this place?"""
    return any(f.file.endswith(file) and abs(f.line - line) <= slack for f in findings)
