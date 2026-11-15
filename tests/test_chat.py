import json
import threading
import urllib.error
import urllib.request

import pytest

from nemolab.chat import clean_history, serve
from nemolab.fake import FakeLLM
from nemolab.llm import Reply


@pytest.fixture
def server():
    started = []

    def start(llm, system=None):
        srv = serve(llm, port=0, system=system)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_port}"

    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def post(url, body, content_type="application/json"):
    request = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), method="POST")
    request.add_header("Content-Type", content_type)
    with urllib.request.urlopen(request) as response:
        return [json.loads(line) for line in response.read().decode().splitlines()]


def test_history_keeps_role_and_text_and_must_end_with_the_user():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo", "thinking": "x"}]
    assert clean_history([*messages, {"role": "user", "content": "?"}])[1] == {"role": "assistant", "content": "yo"}
    for bad in (None, [], messages, [{"role": "tool", "content": "x"}], [{"role": "user", "content": 3}]):
        with pytest.raises(ValueError):
            clean_history(bad)


def test_info_names_the_model(server):
    with urllib.request.urlopen(server(FakeLLM(), system="Be brief.") + "/api/info") as response:
        assert json.loads(response.read()) == {"model": "fake", "num_ctx": 0, "system": "Be brief."}


def test_chat_streams_reasoning_answer_and_stats(server):
    llm = FakeLLM(Reply("4", thinking="2+2", prompt_tokens=10, output_tokens=2, output_seconds=0.5))
    url = server(llm, system="Be brief.")
    events = post(url, {"messages": [{"role": "user", "content": "2+2?"}], "think": False})
    assert [e["type"] for e in events] == ["thinking", "content", "done"]
    assert events[1]["text"] == "4" and events[2]["stats"]["tokens_per_second"] == 4.0
    assert llm.calls[0]["think"] is False
    assert llm.calls[0]["messages"][0] == {"role": "system", "content": "Be brief."}


def test_a_failing_model_is_reported_in_the_stream(server):
    def boom(messages, kwargs):
        raise RuntimeError("Ollama went away")

    events = post(server(FakeLLM(boom)), {"messages": [{"role": "user", "content": "x"}]})
    assert events == [{"type": "error", "message": "Ollama went away"}]


def test_bad_requests_are_refused(server):
    url = server(FakeLLM())
    with pytest.raises(urllib.error.HTTPError) as error:
        post(url, {"messages": []})
    assert error.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as error:  # a plain form post from another website
        post(url, {"messages": [{"role": "user", "content": "x"}]}, content_type="text/plain")
    assert error.value.code == 415
