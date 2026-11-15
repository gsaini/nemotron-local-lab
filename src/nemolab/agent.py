"""A tool-calling agent loop: the model asks for tools, we run them, and send the results back."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .llm import Reply

_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> float:
    """Evaluate arithmetic only. No names, calls or attributes, so the model can't run code."""

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"not allowed in an expression: {ast.dump(node)[:40]}")

    result = walk(ast.parse(expression.replace(",", ""), mode="eval").body)
    return round(result, 10)


class Folder:
    """Read-only access to one folder. Paths can't escape it."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def list_files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())

    def read_file(self, name: str) -> str:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"no such file: {name}")
        return path.read_text()[:20_000]


def _schema(tool: str, description: str, /, **params: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
                "required": list(params),
            },
        },
    }


def file_tools(folder: Folder) -> tuple[list[dict[str, Any]], dict[str, Callable[..., Any]]]:
    """The tool definitions sent to the model, and the functions that implement them."""
    schemas = [
        _schema("list_files", "List the files you can read."),
        _schema("read_file", "Read one file.", name="File name as returned by list_files."),
        _schema(
            "calculate",
            "Evaluate an arithmetic expression exactly. Use it for every sum; don't add numbers in your head.",
            expression="For example: 1240.50 + 3075 + 860.25",
        ),
    ]
    functions = {"list_files": folder.list_files, "read_file": folder.read_file, "calculate": calculate}
    return schemas, functions


@dataclass
class Step:
    reply: Reply
    results: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)  # (tool, arguments, output)


@dataclass
class AgentResult:
    answer: str
    steps: list[Step]
    stopped: str  # "answered" or "max_steps"

    @property
    def tool_calls(self) -> list[str]:
        return [name for step in self.steps for name, _, _ in step.results]


def run_agent(
    llm: Any,
    task: str,
    schemas: list[dict[str, Any]],
    functions: dict[str, Callable[..., Any]],
    *,
    system: str = "You are a careful assistant. Use the tools to look things up instead of guessing.",
    think: bool | None = True,
    max_steps: int = 10,
    on_step: Callable[[Step], None] | None = None,
) -> AgentResult:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    steps: list[Step] = []
    for _ in range(max_steps):
        reply = llm.chat(messages, tools=schemas, think=think)
        step = Step(reply)
        steps.append(step)
        if not reply.tool_calls:
            if on_step:
                on_step(step)
            return AgentResult(reply.content, steps, "answered")
        messages.append(reply.as_message())
        for call in reply.tool_calls:
            try:
                if call.name not in functions:
                    raise ValueError(f"unknown tool {call.name}")
                output = str(functions[call.name](**call.arguments))
            except Exception as error:  # the model sees its mistake and can fix it
                output = f"ERROR: {error}"
            step.results.append((call.name, call.arguments, output))
            messages.append({"role": "tool", "tool_name": call.name, "content": output})
        if on_step:
            on_step(step)
    return AgentResult("", steps, "max_steps")
