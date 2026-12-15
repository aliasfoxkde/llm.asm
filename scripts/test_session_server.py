#!/usr/bin/env python3
"""
Tests of the single-session API (SA7.3/SA7.4) of scripts/server.py:
/v1/sessions create/status/messages/tool_results/close and the /v1/responses
session_id extension, against the CPU build and a small model (no GPU needed):

  ~/LLM/.venv/bin/python scripts/test_session_server.py [-v]

Paths can be overridden with LLMASM_BIN, LLMASM_MODEL, LLMASM_TOKENIZER.
The model's answers are poor; the tests check the protocol, the state machine,
idempotency and revision control. Model-initiated tool calls are best-effort
and skipped when the small model does not emit them.
"""

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from typing import Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.environ.get("LLMASM_BIN", os.path.join(ROOT, "build", "asm-llm"))
MODEL = os.environ.get("LLMASM_MODEL", os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))
TOKENIZER = os.environ.get(
    "LLMASM_TOKENIZER", os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
)

WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


class Server:
    def __init__(self, session=True):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.log = open(os.path.join(ROOT, "build", "test_session_server.log"), "w")
        cmd = [
            sys.executable,
            os.path.join(ROOT, "scripts", "server.py"),
            "--bin",
            BIN,
            "--model",
            MODEL,
            "--tokenizer",
            TOKENIZER,
            "--threads",
            "4",
            "--ctx",
            "2048",
            "--port",
            str(self.port),
            "--chat-template",
            "qwen3",
        ]
        if session:
            cmd.append("--session")
        self.proc = subprocess.Popen(cmd, stderr=self.log)
        for _ in range(600):
            try:
                urllib.request.urlopen(self.url("/health"), timeout=1)
                return
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError("server exited; see build/test_session_server.log") from None
                time.sleep(0.1)
        raise RuntimeError("server did not come up")

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.url(path), data, {"Content-Type": "application/json"}, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as f:
                return f.status, json.loads(f.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


class TestSessionServer(unittest.TestCase):
    srv: Any

    @classmethod
    def setUpClass(cls):
        cls.srv = Server(session=True)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def create(self, **kw):
        body = {"system": "You are a helpful assistant.", **kw}
        st, r = self.srv.request("POST", "/v1/sessions", body)
        self.assertEqual(st, 200, r)
        return r["session_id"]

    def test_create_and_status(self):
        sid = self.create()
        st, r = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertEqual(st, 200, r)
        self.assertEqual(r["session_id"], sid)
        self.assertEqual(r["state"], "ready")
        self.assertEqual(r["revision"], 0)
        self.assertEqual(r["event_count"], 0)
        self.assertEqual(r["queue_length"], 0)
        self.assertIsNone(r["active_operation"])
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_message_round_trip(self):
        sid = self.create(generation={"max_tokens": 16, "temperature": 0})
        st, r = self.srv.request(
            "POST", f"/v1/sessions/{sid}/messages", {"content": "Say hello in one word."}
        )
        self.assertEqual(st, 200, r)
        self.assertEqual(r["session_id"], sid)
        self.assertEqual(r["revision"], 2)  # user event + assistant event
        self.assertIn(r["state"], ("ready", "awaiting_tools"))
        self.assertEqual(r["message"]["role"], "assistant")
        self.assertGreaterEqual(r["usage"]["prompt_tokens"], 1)
        self.assertGreaterEqual(r["usage"]["completion_tokens"], 1)
        st, s = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertEqual(s["event_count"], 2)  # user + assistant
        self.assertEqual(s["revision"], 2)
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_idempotent_retry(self):
        sid = self.create(generation={"max_tokens": 8, "temperature": 0})
        body = {"content": "Hi.", "idempotency_key": "idem-" + os.urandom(8).hex()}
        st, r1 = self.srv.request("POST", f"/v1/sessions/{sid}/messages", body)
        self.assertEqual(st, 200, r1)
        st, r2 = self.srv.request("POST", f"/v1/sessions/{sid}/messages", body)
        self.assertEqual(st, 200, r2)
        self.assertEqual(r1["operation_id"], r2["operation_id"])
        self.assertEqual(r1["message"], r2["message"])
        st, s = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertEqual(s["event_count"], 2)  # no duplicate events
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_stale_revision(self):
        sid = self.create(generation={"max_tokens": 8, "temperature": 0})
        self.srv.request("POST", f"/v1/sessions/{sid}/messages", {"content": "Hi."})
        st, r = self.srv.request(
            "POST", f"/v1/sessions/{sid}/messages", {"content": "Again.", "revision": 0}
        )
        self.assertEqual(st, 409)
        self.assertEqual(r["error"]["code"], "stale_revision")
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_not_found(self):
        st, _ = self.srv.request("GET", "/v1/sessions/sess_nonexistent")
        self.assertEqual(st, 404)
        st, _ = self.srv.request(
            "POST", "/v1/sessions/sess_nonexistent/messages", {"content": "hi"}
        )
        self.assertEqual(st, 404)
        st, _ = self.srv.request("DELETE", "/v1/sessions/sess_nonexistent")
        self.assertEqual(st, 404)

    def test_tool_results_validation(self):
        sid = self.create(tools=[WEATHER])
        st, _ = self.srv.request("POST", f"/v1/sessions/{sid}/tool_results", {"results": []})
        self.assertEqual(st, 400)
        st, _ = self.srv.request(
            "POST", f"/v1/sessions/{sid}/tool_results", {"results": [{"output": "x"}]}
        )
        self.assertEqual(st, 400)
        # no pending batch -> invalid state
        st, r = self.srv.request(
            "POST",
            f"/v1/sessions/{sid}/tool_results",
            {"results": [{"call_id": "call_x", "output": "x"}]},
        )
        self.assertEqual(st, 409)
        self.assertEqual(r["error"]["code"], "invalid_state")
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_responses_session(self):
        sid = self.create(generation={"max_tokens": 16, "temperature": 0})
        st, r = self.srv.request(
            "POST",
            "/v1/responses",
            {"session_id": sid, "input": "Say hi.", "max_output_tokens": 16},
        )
        self.assertEqual(st, 200, r)
        self.assertEqual(r["object"], "response")
        self.assertEqual(r["session_id"], sid)
        self.assertTrue(r["id"].startswith("resp_"))
        self.assertIn(r["status"], ("completed", "incomplete"))
        self.assertIsInstance(r["output"], list)
        self.assertIn("usage", r)
        self.assertIn("input_tokens", r["usage"])
        # previous_response_id cannot be combined with session_id
        st, _ = self.srv.request(
            "POST",
            "/v1/responses",
            {"session_id": sid, "previous_response_id": "resp_x", "input": "hi"},
        )
        self.assertEqual(st, 400)
        self.srv.request("DELETE", f"/v1/sessions/{sid}")

    def test_close(self):
        sid = self.create()
        st, r = self.srv.request("DELETE", f"/v1/sessions/{sid}")
        self.assertEqual(st, 200, r)
        self.assertTrue(r["deleted"])
        st, _ = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertEqual(st, 404)

    def test_tool_flow_best_effort(self):
        """Model-initiated tool calls are best-effort with a small model."""
        sid = self.create(tools=[WEATHER], generation={"max_tokens": 96, "temperature": 0})
        st, r = self.srv.request(
            "POST",
            f"/v1/sessions/{sid}/messages",
            {"content": "What is the weather in Paris? Use the get_weather tool."},
        )
        self.assertEqual(st, 200, r)
        calls = r["message"].get("tool_calls")
        if not calls:
            self.srv.request("DELETE", f"/v1/sessions/{sid}")
            self.skipTest("model did not emit a tool call")
        self.assertEqual(r["state"], "awaiting_tools")
        st, s = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertIn(calls[0]["id"], s["pending_tool_calls"])
        # submit the tool result and get the continuation
        st, r2 = self.srv.request(
            "POST",
            f"/v1/sessions/{sid}/tool_results",
            {"results": [{"call_id": calls[0]["id"], "output": '{"temp_c": 21, "sky": "clear"}'}]},
        )
        self.assertEqual(st, 200, r2)
        self.assertEqual(r2["state"], "ready")
        st, s = self.srv.request("GET", f"/v1/sessions/{sid}")
        self.assertEqual(s["event_count"], 4)  # user + assistant + tool_result + assistant
        self.srv.request("DELETE", f"/v1/sessions/{sid}")


class TestLegacyMode(unittest.TestCase):
    srv: Any
    """Without --session the session API is absent; legacy routes are untouched."""

    @classmethod
    def setUpClass(cls):
        cls.srv = Server(session=False)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def test_session_api_absent(self):
        st, _r = self.srv.request("POST", "/v1/sessions", {})
        self.assertEqual(st, 404)
        st, _ = self.srv.request("GET", "/v1/sessions/sess_x")
        self.assertEqual(st, 404)

    def test_legacy_routes_work(self):
        st, r = self.srv.request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0},
        )
        self.assertEqual(st, 200, r)
        self.assertIn("choices", r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
