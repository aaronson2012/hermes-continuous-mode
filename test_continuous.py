"""Exercise the real Hermes CLI, gateway, session store and tools with a local model."""

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import inference

HERMES = [sys.executable, "-m", "hermes_cli.main"]


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"test-model"}]}')

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state = self.server
        if not state.slot.acquire(False):
            state.overlap = True
            state.slot.acquire()
        try:
            self.respond(request, state)
        except (BrokenPipeError, ConnectionResetError):
            pass  # manual stop during a stream
        finally:
            state.slot.release()

    def respond(self, request, state):
        history = request["messages"]
        message = {"role": "assistant", "content": "recovered"}
        normal = "GOAL_MARKER" in str(history[1]["content"])
        if request["model"] == "test-title":
            state.titled = True
            time.sleep(1)  # force contention with the next main request
            message["content"] = "Test title"
        elif normal and history[-1]["role"] == "tool":
            state.review = json.loads(history[-1]["content"])
            message["content"] = "Reviewed"
        elif normal:
            state.chat_prompts.append(history[0]["content"])
            message["content"] = "Understood"
            if match := re.search(r'session_search\(session_id="([^"]+)"\)', history[0]["content"]):
                message.update(content=None, tool_calls=[{
                    "index": 0, "id": "review", "type": "function",
                    "function": {"name": "session_search", "arguments": json.dumps({"session_id": match[1]})},
                }])
        elif not state.calls or (state.search_again and history[-1]["content"] == state.calls[0][-1]["content"]):
            state.search_again = False
            message.update(content=None, tool_calls=[{
                "index": 0, "id": f"search{len(state.calls)}", "type": "function",
                "function": {"name": "session_search", "arguments": "{}"},
            }])
        elif len(state.calls) == 1:
            message["content"] = "goals checked"
        elif state.failure is None or time.monotonic() - state.failure < 2:
            # Fail the stream and Hermes' immediate non-streaming probe.
            state.failure = state.failure or time.monotonic()
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"overloaded","type":"server_error"}}')
            return
        if request["model"] == "test-model" and not normal:
            state.calls.append(history)
            if history[-1]["role"] == "tool" and "GOAL_MARKER_B" in str(history[-1]):
                state.found.set()
            if len(state.calls) >= 4 and not message.get("tool_calls"):
                state.ready.set()
                time.sleep(0.5)
        self.send_response(200)
        base = dict(id="test", model=request["model"], created=int(time.time()))
        finish = "tool_calls" if "tool_calls" in message else "stop"
        if request.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, reason in [(message, None), ({}, finish)]:
                chunk = dict(base, object="chat.completion.chunk",
                             choices=[dict(index=0, delta=delta, finish_reason=reason)])
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.end_headers()
            reply = dict(base, object="chat.completion",
                         choices=[dict(index=0, message=message, finish_reason=finish)])
            self.wfile.write(json.dumps(reply).encode())


class InferenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_stream_close_and_cancelled_waiter(self):
        started, finish = asyncio.Event(), asyncio.Event()

        @inference.serialized_async
        async def auxiliary():
            started.set()
            await finish.wait()

        stream = inference.serialized_stream(lambda: (i for i in range(2)))()
        task = asyncio.create_task(auxiliary())
        await asyncio.sleep(0)
        self.assertEqual(next(stream), 0)
        self.assertFalse(started.is_set())
        stream.close()
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(inference._slot.locked())
        finish.set()
        request = inference.serialized(lambda: "done")
        self.assertEqual(await asyncio.wait_for(asyncio.to_thread(request), 2), "done")


class ContinuousTest(unittest.TestCase):
    def test_session(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        home = root / "profile"
        (home / "plugins").mkdir(parents=True)
        (home / "plugins/hermes-continuous-mode").symlink_to(Path(__file__).resolve().parent)
        (home / "SOUL.md").write_text("SOUL_MARKER")
        (home / "memories").mkdir()
        (home / "memories/MEMORY.md").write_text("MEMORY_MARKER")
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Model))
        server.calls, server.failure, server.overlap, server.titled = [], None, False, False
        server.chat_prompts = []
        server.search_again = False
        server.found = threading.Event()
        server.slot, server.ready = threading.Lock(), threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        route = dict(provider="custom", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                     api_key="test-only")
        config = {
            "model": dict(route, default="test-model", context_length=128000),
            "agent": dict(system_prompt="CUSTOM_MARKER", api_max_retries=1, auto_recovery_cycles=0),
            "platform_toolsets": {"cli": ["session_search", "memory"]},
            "auxiliary": {"title_generation": dict(route, model="test-title")},
        }
        env = dict(PATH=os.environ["PATH"], HOME=str(root), HERMES_HOME=str(home),
                   HERMES_RUNTIME_DIR=str(root / "runtime"))
        self.addCleanup(subprocess.run, [*HERMES, "gateway", "stop", "--yes"],
                        cwd=root, env=env, timeout=40)

        def toggle(enabled):
            plugin = "hermes-continuous-mode"
            config["plugins"] = {"enabled" if enabled else "disabled": [plugin]}
            (home / "config.yaml").write_text(json.dumps(config))
            if (home / "state.db").exists():
                # Same gateway reload as `hermes plugins enable/disable`, without
                # creating a new package environment in every temporary profile.
                subprocess.run([sys.executable, "-c", "from hermes_cli.plugins_activation import "
                                "reload_running_gateway; assert reload_running_gateway()['reloaded']"],
                               env=env, cwd=root, timeout=30, check=True)

        def chat(text):
            subprocess.run([*HERMES, "chat", "--source", "cli", "--oneshot", "-q", text],
                           env=env, cwd=root, timeout=60, check=True)

        def hidden_session():
            with sqlite3.connect(home / "state.db") as db:
                rows = db.execute("SELECT id, hidden FROM sessions WHERE source='tool'").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1], 1)
            return rows[0][0]

        toggle(False)
        chat("My goal is GOAL_MARKER_A.")
        self.assertFalse(server.calls)
        toggle(True)
        self.assertTrue(server.ready.wait(40))
        chat("My new goal is GOAL_MARKER_B.")
        server.search_again = True
        self.assertTrue(server.found.wait(15))
        toggle(False)
        session = hidden_session()
        time.sleep(1)
        before = len(server.calls)
        self.assertIn("retrying in 3s", (home / "logs/gateway.log").read_text())
        self.assertTrue(server.titled)
        self.assertFalse(server.overlap)
        self.assertEqual([m["role"] for m in server.calls[1]], ["system", "user", "assistant", "tool"])
        self.assertIn("GOAL_MARKER_A", str(server.calls[1][-1]))

        chat("Review GOAL_MARKER_B.")
        notice = f'session_search(session_id="{session}")'
        self.assertEqual([prompt.count(notice) for prompt in server.chat_prompts], [0, 1, 0])
        self.assertEqual(server.calls[0][0]["content"].count(notice), 1)
        self.assertEqual(server.review["session_id"], session)
        self.assertIn("goals checked", str(server.review["messages"]))
        self.assertEqual(len(server.calls), before)
        server.ready.clear()
        toggle(True)
        self.assertTrue(server.ready.wait(30))
        toggle(False)
        self.assertEqual(session, hidden_session())
        history = server.calls[before]
        for marker in ("CUSTOM_MARKER", "SOUL_MARKER", "MEMORY_MARKER", "GOAL_MARKER_B", "recovered"):
            self.assertIn(marker, str(history))
        prompts = [m["content"] for m in history if m["role"] == "user"]
        self.assertGreater(len(prompts), 1)
        self.assertIn("session_search", prompts[0])
        self.assertIn("Work sequentially without subagents.", prompts[0])
        self.assertNotIn("Work sequentially without subagents.", server.chat_prompts[1])
        self.assertEqual(len(set(prompts)), 1)


if __name__ == "__main__":
    unittest.main()
