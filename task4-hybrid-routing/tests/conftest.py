"""Live tests: a real server on a free port, the real Gemini API (keys from .env), a client speaking the same
WebSocket protocol as the browser."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest
import websockets

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(env_extra: Dict[str, str]):
    port = _free_port()
    env = dict(os.environ, PORT=str(port), PYTHONUNBUFFERED="1", ACTION_TIMEOUT_S="2",
               DB_PATH=str(ROOT / "logs" / ("test-%d.db" % port)),
               MEMORY_DB_PATH=str(ROOT / "logs" / ("test-memory-%d.db" % port)), **env_extra)
    # The server's output goes to a file: a pipe nobody reads fills up and freezes the server mid-test.
    (ROOT / "logs").mkdir(exist_ok=True)
    out_path = ROOT / "logs" / ("server-%d.log" % port)
    out = open(out_path, "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "app"], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
    url = "http://127.0.0.1:%d" % port
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/health", timeout=1)
            return proc, url
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start: " + out_path.read_text(errors="replace")[-2000:])


@pytest.fixture(scope="session")
def server():
    proc, url = _start({})
    yield url
    proc.kill()


@pytest.fixture(scope="session")
def broken_cloud_server():
    """A server whose cloud model does not exist: every cloud call fails, as an outage would."""
    proc, url = _start({"LLM_MODELS": "no-such-model-exists", "TOTAL_DEADLINE_S": "6", "FIRST_WORD_TIMEOUT_S": "3"})
    yield url
    proc.kill()


@pytest.fixture(scope="session")
def small_server():
    """A server whose history budget is tiny, so folding into the summary happens within a few turns."""
    proc, url = _start({"HISTORY_BUDGET_TOKENS": "30", "KEEP_RECENT_TURNS": "2"})
    yield url
    proc.kill()


def session_view(url: str, sid: str) -> Dict[str, Any]:
    with urllib.request.urlopen("%s/api/session/%s" % (url, sid), timeout=5) as r:
        return json.loads(r.read())


class Chat:
    """A test client: everything the server sends is kept in order in `log`."""

    def __init__(self, url: str) -> None:
        self.ws_url = url.replace("http://", "ws://") + "/ws"
        self.log: List[Dict[str, Any]] = []
        self.ws = None
        self.sid: Optional[str] = None
        self.welcome: Dict[str, Any] = {}
        self._reader = None
        self._new = asyncio.Event()

    async def connect(self, sid: Optional[str] = None, user: Optional[str] = None) -> "Chat":
        self.ws = await websockets.connect(self.ws_url, max_size=None)
        await self.ws.send(json.dumps({"type": "hello", "session": sid, "user": user}))
        self.welcome = json.loads(await self.ws.recv())
        self.sid = self.welcome["session"]
        self._reader = asyncio.create_task(self._read())
        return self

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                msg["_t"] = time.monotonic()
                self.log.append(msg)
                self._new.set()
        except Exception:
            pass

    async def send(self, **msg: Any) -> float:
        await self.ws.send(json.dumps(msg))
        return time.monotonic()

    async def wait(self, pred: Callable[[Dict[str, Any]], bool], timeout: float = 60.0, since: int = 0) -> Dict[str, Any]:
        end = time.monotonic() + timeout
        while True:
            for m in self.log[since:]:
                if pred(m):
                    return m
            left = end - time.monotonic()
            if left <= 0:
                raise AssertionError("timed out; last messages: %s" % [
                    {k: v for k, v in m.items() if k != "messages"} for m in self.log[-6:]])
            self._new.clear()
            try:
                await asyncio.wait_for(self._new.wait(), left)
            except asyncio.TimeoutError:
                pass

    async def ask(self, text: str, timeout: float = 60.0) -> Dict[str, Any]:
        """Send a message and wait for its reply to end. Returns {'turn', 'text', 'end'}."""
        start = len(self.log)
        await self.send(type="message", text=text)
        begun = await self.wait(lambda m: m["type"] == "turn_start", timeout, since=start)
        end = await self.wait(lambda m: m["type"] == "turn_end" and m["turn"] == begun["turn"], timeout, since=start)
        return {"turn": begun["turn"], "text": self.text_of(begun["turn"]), "end": end}

    def text_of(self, turn: int) -> str:
        return "".join(m["text"] for m in self.log if m["type"] == "delta" and m["turn"] == turn)

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        if self._reader is not None:
            self._reader.cancel()


def run(coro):
    return asyncio.run(coro)
