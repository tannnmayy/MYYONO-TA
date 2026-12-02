"""The on-device model: any OpenAI-compatible server on this machine.

llama.cpp's llama-server (what this project runs: Qwen3-1.7B, Q8, on the laptop GPU through Vulkan), Ollama and
LM Studio all speak the same `/v1/chat/completions` API, so swapping runtimes is a URL and a model name.

One call per turn, not streamed: replies are short (a greeting, a fact, one action), and a whole reply in ~0.3 s
needs no streaming. Availability is a TCP probe cached for 5 s (DUET's `_fast_listening`): a stopped server is known
in a millisecond, not after a timeout.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import httpx

from .router import clean_reply


_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def salvage_calls(text: str) -> Tuple[List[Tuple[str, Dict[str, Any]]], str]:
    """Tool calls a small model wrote as text ('{"function": "set_reminder", "arguments": {...}}', or inside
    <tool_call> tags) instead of as structured calls (seen with Qwen3-4B, 2 Dec 2026; DUET's local client did the
    same). Returns (calls, the text without them)."""
    found = []
    named = re.match(r"^\s*(ask_cloud|set_reminder|list_reminders)\s*(\{.*\})?\s*$", text, re.S)
    if named:                 # 'ask_cloud\n{"reason": ...}': the tool's name, then its arguments (seen 2 Dec 2026)
        try:
            args = json.loads(named.group(2)) if named.group(2) else {}
        except ValueError:
            args = {}
        return [(named.group(1), args if isinstance(args, dict) else {})], ""
    blobs = [m.group(1) for m in _CALL_TAG.finditer(text)]
    if not blobs:
        m = re.search(r"\{.*\}", text, re.S)      # a call written as JSON, maybe after a prefix ("**Answer:** {...}")
        blobs = [m.group(0)] if m else []
    for blob in blobs:
        try:
            data = json.loads(blob)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("name") or data.get("function")
        args = data.get("arguments", data.get("parameters"))
        if args is None:      # flat: {"name": "set_reminder", "text": "...", "time": "19:00"} (seen 2 Dec 2026)
            args = {k: v for k, v in data.items() if k not in ("name", "function")}
        if isinstance(name, dict):                       # {"function": {"name": ..., "arguments": ...}}
            name, args = name.get("name"), name.get("arguments") or args
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if name:
            found.append((str(name), args if isinstance(args, dict) else {}))
    if not found:
        return [], text
    return found, _CALL_TAG.sub("", text).strip() if _CALL_TAG.search(text) else ""


class LocalUnavailable(Exception):
    """The on-device model could not answer (not running, too slow, or an error)."""


@dataclass
class LocalReply:
    text: str
    calls: List[Tuple[str, Dict[str, Any]]]
    seconds: float
    usage: Dict[str, int] = field(default_factory=dict)


class LocalLLM:
    def __init__(self, base_url: str, model: str, timeout_s: float = 4.0) -> None:
        self.base_url, self.model, self.timeout_s = base_url.rstrip("/"), model, timeout_s
        self._client = httpx.AsyncClient(timeout=timeout_s)
        u = urllib.parse.urlparse(self.base_url)
        self._host, self._port = u.hostname or "127.0.0.1", u.port or (443 if u.scheme == "https" else 80)
        self._probed_at, self._up = 0.0, False

    async def available(self) -> bool:
        if time.monotonic() - self._probed_at < 5.0:
            return self._up
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(self._host, self._port), 0.3)
            writer.close()
            self._up = True
        except Exception:
            self._up = False
        self._probed_at = time.monotonic()
        return self._up

    def _down(self) -> None:
        self._up, self._probed_at = False, time.monotonic()

    async def chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                   max_tokens: int = 300, tool_choice: str = "auto") -> LocalReply:
        """tool_choice "required" when the words plainly ask for an action: the server then constrains the output to
        a structured tool call (a small model otherwise sometimes writes the call as text)."""
        if tool_choice == "none":
            # no tools at all, rather than tools the model is told not to use: llama.cpp still showed them to the
            # model, and Qwen3-4B answered "hi there!" with ask_cloud (measured 2 Dec 2026)
            tools, tool_choice = [], "auto"
        body = {"model": self.model, "messages": messages, "tools": tools or None, "tool_choice": tool_choice if tools else None,
                "temperature": 0.2, "max_tokens": max_tokens,
                # Qwen3 reasons before answering unless told not to: the router wants a decision in ~0.3 s
                "chat_template_kwargs": {"enable_thinking": False}}
        body = {k: v for k, v in body.items() if v is not None}
        t0 = time.monotonic()
        try:
            r = await self._client.post(self.base_url + "/chat/completions", json=body)
            r.raise_for_status()
            data = r.json()
        except httpx.ConnectError as exc:
            self._down()
            raise LocalUnavailable("the on-device model is not running") from exc
        except httpx.TimeoutException as exc:
            raise LocalUnavailable("the on-device model took longer than %.0f s" % self.timeout_s) from exc
        except Exception as exc:
            raise LocalUnavailable("the on-device model failed: %s" % str(exc)[:120]) from exc
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_unparsed": fn.get("arguments")}
            calls.append((str(fn.get("name") or ""), args if isinstance(args, dict) else {}))
        text = clean_reply(msg.get("content") or "")
        if not calls:
            calls, text = salvage_calls(text)
        u = data.get("usage") or {}
        return LocalReply(text, calls, time.monotonic() - t0,
                          {"input": int(u.get("prompt_tokens") or 0), "output": int(u.get("completion_tokens") or 0)})

    async def warm_up(self) -> None:
        """The first request pays one-time costs (~3 s measured); pay them at start-up, not on the user's turn."""
        try:
            if await self.available():
                await self.chat([{"role": "user", "content": "hi"}], [], max_tokens=4)
        except Exception:
            pass
