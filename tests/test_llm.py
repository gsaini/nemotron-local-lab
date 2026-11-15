from types import SimpleNamespace

import pytest
from ollama import ChatResponse, Message

from nemolab.llm import LLM, ModelNotReady, to_reply


def response(content="", thinking=None, tool_calls=None, **stats):
    defaults = dict(prompt_eval_count=100, prompt_eval_duration=500_000_000, eval_count=40, eval_duration=2_000_000_000)
    message = Message(role="assistant", content=content, thinking=thinking, tool_calls=tool_calls)
    return ChatResponse(model="m", message=message, done=True, **{**defaults, **stats})


class StubClient:
    def __init__(self, reply=None, chunks=None, models=("nemotron-3-nano:30b",)):
        self.reply, self.chunks, self.models, self.kwargs = reply, chunks, models, None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        return iter(self.chunks) if kwargs.get("stream") else self.reply

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.models])


def test_reply_carries_speed_and_tool_calls():
    call = Message.ToolCall(function=Message.ToolCall.Function(name="calculate", arguments={"expression": "1+1"}))
    reply = to_reply(response("hi", thinking="hmm", tool_calls=[call]))
    assert (reply.content, reply.thinking) == ("hi", "hmm")
    assert reply.tokens_per_second == 20 and reply.prefill_per_second == 200
    assert reply.as_message()["tool_calls"] == [{"function": {"name": "calculate", "arguments": {"expression": "1+1"}}}]


def test_chat_sends_think_format_and_a_window():
    client = StubClient(reply=response("ok"))
    llm = LLM(client=client, num_ctx=8192)
    llm.chat([{"role": "user", "content": "x"}], think=False, format={"type": "object"}, options={"temperature": 0})
    assert client.kwargs["think"] is False and client.kwargs["format"] == {"type": "object"}
    assert client.kwargs["options"] == {"num_ctx": 8192, "temperature": 0}


def test_stream_splits_reasoning_from_answer():
    chunks = [response(thinking="let me "), response(thinking="see"), response("4"), response("2", eval_count=7)]
    llm = LLM(client=StubClient(chunks=chunks))
    pieces = list(llm.stream([{"role": "user", "content": "x"}]))
    assert pieces == [("thinking", "let me "), ("thinking", "see"), ("content", "4"), ("content", "2")]
    assert (llm.last.content, llm.last.thinking, llm.last.output_tokens) == ("42", "let me see", 7)


def test_check_explains_a_missing_model():
    with pytest.raises(ModelNotReady, match="ollama pull nemotron-3-nano:4b"):
        LLM("nemotron-3-nano:4b", client=StubClient()).check()
    LLM("nemotron-3-nano:30b", client=StubClient()).check()
