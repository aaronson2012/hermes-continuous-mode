"""Exercise the real Hermes CLI, gateway, session store and tools with a local model."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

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
        if request["model"] == "test-title":
            state.titled = True
            time.sleep(1)  # force contention with the next main request
            message["content"] = "Test title"
        elif len(state.calls) == 0:
            message.update(content=None, tool_calls=[{
                "index": 0, "id": "read1", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"sample.txt"}'},
            }])
        elif len(state.calls) == 1:
            message["content"] = "file read"
        elif state.failure is None or time.monotonic() - state.failure < 2:
            # Fail the stream and Hermes' immediate non-streaming probe.
            state.failure = state.failure or time.monotonic()
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"overloaded","type":"server_error"}}')
            return
        if request["model"] == "test-model":
            state.calls.append(history)
            if len(state.calls) >= 4:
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
        self.enterContext(patch.object(inference, "_subscription", "test"))
        self.enterContext(patch.object(inference, "_viewers", {"test": True}))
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
        (root / "sample.txt").write_text("TOOL_RESULT_MARKER")
        (root / "AGENTS.md").write_text("PROJECT_MARKER")
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Model))
        server.calls, server.failure, server.overlap, server.titled = [], None, False, False
        server.slot, server.ready = threading.Lock(), threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        route = dict(provider="custom", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                     api_key="test-only")
        (home / "config.yaml").write_text(json.dumps({
            "model": dict(route, default="test-model", context_length=128000),
            "agent": dict(system_prompt="CUSTOM_MARKER", api_max_retries=1, auto_recovery_cycles=0),
            "platform_toolsets": {"cli": ["file"]},
            "auxiliary": {"title_generation": dict(route, model="test-title")},
            "plugins": {"enabled": ["hermes-continuous-mode"]},
        }))
        env = dict(PATH=os.environ["PATH"], HOME=str(root), HERMES_HOME=str(home),
                   HERMES_RUNTIME_DIR=str(root / "runtime"))
        self.addCleanup(subprocess.run, [*HERMES, "gateway", "stop"], cwd=root, env=env, timeout=40)

        def launch(sig, *args):
            server.ready.clear()
            with subprocess.Popen([*HERMES, "continuous", *args], cwd=root, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                deadline = time.monotonic() + 70
                while proc.poll() is None and not server.ready.wait(0.1) and time.monotonic() < deadline:
                    pass
                proc.send_signal(sig)
                try:
                    output, _ = proc.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise
            self.assertTrue(server.ready.is_set(), output)
            self.assertEqual(proc.returncode, 0, output)
            return output

        output = launch(signal.SIGINT)
        self.assertIn("retrying in 3s", output)
        self.assertIn("recovered", output)
        self.assertTrue(server.titled)
        self.assertFalse(server.overlap)
        self.assertEqual([m["role"] for m in server.calls[1]], ["system", "user", "assistant", "tool"])
        session = output.split("Session: ")[1].splitlines()[0]
        before = len(server.calls)
        self.assertIn(f"Session: {session}", launch(signal.SIGTERM, "--resume", session))
        self.assertGreater(len(server.calls), before)
        history = server.calls[before]
        for marker in ("CUSTOM_MARKER", "PROJECT_MARKER", "SOUL_MARKER", "TOOL_RESULT_MARKER", "recovered"):
            self.assertIn(marker, str(history))
        self.assertEqual({m["content"] for m in history if m["role"] == "user"}, {"Continue."})


if __name__ == "__main__":
    unittest.main()
