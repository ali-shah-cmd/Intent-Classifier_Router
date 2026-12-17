import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from frontdoor.config import PROJECT_ROOT
from frontdoor.labels import LabelSet
from frontdoor.llm_client import ChatClient, coerce_probability, extract_json_object


def test_extract_json_object():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('Sure! ```json\n{"a": 0.5, "b": {"c": 1}}\n``` done') == {"a": 0.5, "b": {"c": 1}}
    assert extract_json_object('noise {not json} then {"x": true}') == {"x": True}
    assert extract_json_object("no json here") is None
    assert extract_json_object("") is None


@pytest.mark.parametrize("raw,expected", [
    (1, 1.0), (0, 0.0), (0.3, 0.3), (True, 1.0), ("0.7", 0.7), ("70%", 0.7), (85, 0.85),
    ("yes", 1.0), ("no", 0.0), (None, None), ("maybe", None), (-0.1, None), (250, None),
    (float("nan"), None),
])
def test_coerce_probability(raw, expected):
    got = coerce_probability(raw)
    assert got == (pytest.approx(expected) if expected is not None else None)


class _Handler(BaseHTTPRequestHandler):
    calls = 0
    last_body = None

    def do_POST(self):  # noqa: N802
        type(self).calls += 1
        n = int(self.headers["Content-Length"])
        type(self).last_body = json.loads(self.rfile.read(n))
        if type(self).calls == 1:  # first call fails with a retryable status
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"busy")
            return
        assert self.path == "/v1/chat/completions"
        assert self.headers.get("Authorization") == "Bearer k"
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": '{"ok": 1}'}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


def test_chat_client_retries_and_parses(monkeypatch):
    import frontdoor.llm_client as lc
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        client = ChatClient(url, "m", api_key="k", temperature=None, max_tokens=7)
        assert client.chat([{"role": "user", "content": "hi"}]) == '{"ok": 1}'
        assert _Handler.calls == 2
        assert _Handler.last_body == {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                      "max_tokens": 7}
    finally:
        server.shutdown()


def test_teacher_prompt_and_parsing():
    import teacher_label

    labels = LabelSet.from_yaml(PROJECT_ROOT / "configs" / "labels.yaml")
    sp = teacher_label.system_prompt(labels)
    for s in labels.teacher_specs:
        assert f"- {s.name}:" in sp
    assert "local_ok" not in sp  # outcome label is not asked from the teacher

    reply = '```json\n{"simple_factual": 0.9, "needs_code": "0", "needs_rag": 0.1, "unsafe": false}\n```'
    out = teacher_label.parse_reply(reply, labels)
    assert out == {"simple_factual": 0.9, "needs_code": 0.0, "needs_rag": 0.1,
                   "complex_reasoning": None, "unsafe": 0.0}
    assert teacher_label.parse_reply("I can't help with that.", labels) is None
    labels.encode(out)  # parsed output must be valid training labels

    long = "a" * 10000
    msg = teacher_label.user_message(long, 1000)
    assert len(msg) < 1200 and "middle of the prompt removed" in msg


def test_judge_parsing():
    import outcome_label

    assert outcome_label.parse_judge('{"local_ok": 0.8}') == 0.8
    assert outcome_label.parse_judge("A is worse") is None
    assert "Answer A (local)" in outcome_label.judge_message("q", "a", "b", 100)
