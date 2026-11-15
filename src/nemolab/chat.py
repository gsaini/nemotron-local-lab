"""A chat API for a local model, standard library only. The UI lives in its own repo (Hearth).

`GET /api/info` names the model, and `POST /api/chat` takes the conversation as JSON and
streams newline-delimited JSON events back:

    {"type": "thinking", "text": "..."}   pieces of the reasoning trace
    {"type": "content", "text": "..."}    pieces of the answer
    {"type": "done", "stats": {...}}      token counts and speeds, as in demo 1
    {"type": "error", "message": "..."}   if the model call fails part-way
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ROLES = {"system", "user", "assistant"}


def clean_history(raw: Any) -> list[dict[str, str]]:
    """Keep only role and text from what the browser sent; earlier reasoning is not sent back to the model."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("messages must be a non-empty list")
    history = []
    for message in raw:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ROLES
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError("each message needs a role (system, user or assistant) and text content")
        history.append({"role": message["role"], "content": message["content"]})
    if history[-1]["role"] != "user":
        raise ValueError("the last message must come from the user")
    return history


def events(llm: Any, messages: list[dict[str, str]], think: bool) -> Iterator[dict[str, Any]]:
    """The model's stream as JSON-ready events, ending with the same speed figures demo 1 prints."""
    for kind, text in llm.stream(messages, think=think):
        yield {"type": kind, "text": text}
    r = llm.last
    yield {
        "type": "done",
        "stats": {
            "prompt_tokens": r.prompt_tokens,
            "output_tokens": r.output_tokens,
            "prefill_per_second": round(r.prefill_per_second, 1),
            "tokens_per_second": round(r.tokens_per_second, 1),
            "wall_seconds": round(r.wall_seconds, 2),
            "num_ctx": llm.num_ctx,
        },
    }


def make_handler(llm: Any, system: str | None = None) -> type[BaseHTTPRequestHandler]:
    # One generation at a time: `llm.last` is shared, and a local model serves one request well, not two.
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # keep the terminal quiet; errors reach the client in the stream

        def do_GET(self) -> None:
            if self.path == "/api/info":
                self._json(HTTPStatus.OK, {"model": llm.model, "num_ctx": llm.num_ctx, "system": system or ""})
            else:
                self._json(
                    HTTPStatus.NOT_FOUND, {"error": "not found; this server is the API: GET /api/info, POST /api/chat"}
                )

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            # Requiring JSON makes browsers send a CORS preflight, so other websites can't drive your model.
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send application/json"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                messages = clean_history(body.get("messages") if isinstance(body, dict) else None)
            except ValueError as error:  # includes malformed JSON
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            if system:
                messages = [{"role": "system", "content": system}, *messages]

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with lock:
                stream = events(llm, messages, bool(body.get("think", True)))
                try:
                    for event in stream:
                        self._line(event)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the page pressed Stop; closing the stream below stops generation
                except Exception as error:  # Ollama went away, the model can't think, ...
                    try:
                        self._line({"type": "error", "message": str(error)})
                    except OSError:
                        pass
                finally:
                    stream.close()

        def _line(self, event: dict[str, Any]) -> None:
            self.wfile.write(json.dumps(event).encode() + b"\n")
            self.wfile.flush()

        def _send(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

    return Handler


def serve(llm: Any, host: str = "127.0.0.1", port: int = 8000, system: str | None = None) -> ThreadingHTTPServer:
    """A server ready for `serve_forever()`; port 0 picks a free port."""
    return ThreadingHTTPServer((host, port), make_handler(llm, system))
