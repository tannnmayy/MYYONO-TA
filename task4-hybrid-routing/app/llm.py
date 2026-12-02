"""The language model, through Google's API, streamed.

One small interface: `stream(system, contents, tools)` yields ("text", piece) as the answer arrives and finally
("done", Step) with the model's whole turn (its function calls, and their thought signatures, which Gemini 3
needs back in the next step of a tool chain).

Reliability, borrowed from DUET's model client (duet_voice/gemma_api.py), simplified for streaming:
- several keys (one per Google project) and several models, tried in order until one starts answering;
- a key that hits its rate limit rests for the delay Google asks for; a refused key rests for 30 minutes;
- a model gets FIRST_WORD_TIMEOUT_S to start answering, all attempts together TOTAL_DEADLINE_S;
- once an answer has started we stay with that model: a failure part-way raises StreamBroken (the caller keeps
  what the user already saw) rather than silently starting a different answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from .config import CONFIG, Config

log = logging.getLogger("task1.llm")


class LLMUnavailable(Exception):
    """No model started answering: every key and model failed or timed out."""


class StreamBroken(Exception):
    """An answer started, then the connection failed part-way."""


@dataclass
class Step:
    content: types.Content            # the model's turn exactly as returned
    calls: List[types.FunctionCall]   # the tools it asked for, in order
    model: str


def _code(exc: BaseException) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"\s*(\d{3})\b", str(exc))
    return int(m.group(1)) if m else None


def _retry_after(exc: BaseException) -> float:
    m = re.search(r"retry in ([\d.]+)s", str(exc)) or re.search(r"retryDelay\W+([\d.]+)s", str(exc))
    return min(60.0, float(m.group(1))) if m else 30.0


def _short(exc: BaseException) -> str:
    return ("%s %s" % (type(exc).__name__, str(exc).split("\n")[0]))[:140]


async def _close(stream: Any) -> None:
    close = getattr(stream, "aclose", None)
    if close is not None:
        try:
            await asyncio.wait_for(close(), 1.0)
        except BaseException:   # closing is best effort
            pass


class LLM:
    def __init__(self, cfg: Config = CONFIG) -> None:
        if not cfg.keys:
            raise RuntimeError("no Google API key: set GOOGLE_API_KEYS (or GOOGLE_API_KEY) in .env")
        self.cfg = cfg
        self._clients: Dict[int, genai.Client] = {}
        self._rest_until: Dict[Tuple[str, int], float] = {}   # (model, key index) -> monotonic time
        self._next_key = 0

    def _client(self, i: int) -> genai.Client:
        if i not in self._clients:
            self._clients[i] = genai.Client(api_key=self.cfg.keys[i])
        return self._clients[i]

    def _attempts(self) -> List[Tuple[str, int]]:
        """(model, key) pairs to try: models in order of preference, keys in turn (spreading the load)."""
        n = len(self.cfg.keys)
        start, self._next_key = self._next_key, (self._next_key + 1) % n
        now = time.monotonic()
        return [(m, (start + j) % n) for m in self.cfg.models for j in range(n)
                if self._rest_until.get((m, (start + j) % n), 0.0) <= now]

    def _failed(self, model: str, i: int, exc: BaseException) -> None:
        code, text = _code(exc), str(exc)
        if code == 429:
            self._rest_until[(model, i)] = time.monotonic() + _retry_after(exc)
        elif code in (400, 401, 403) and ("API key" in text or "API_KEY" in text or code == 401):
            for m in self.cfg.models:          # the key itself is refused
                self._rest_until[(m, i)] = time.monotonic() + 1800
        elif code == 404:                      # the model is not served to this key
            self._rest_until[(model, i)] = time.monotonic() + 600
        log.warning("llm: %s on key %d failed: %s", model, i + 1, _short(exc))

    def _config(self, system: str, tools: Optional[List[types.FunctionDeclaration]],
                json_mode: bool = False) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=tools)] if tools else None,
            response_mime_type="application/json" if json_mode else None,
            # our own tool loop runs every call: the SDK must never run one by itself
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))

    async def stream(self, system: str, contents: List[types.Content],
                     tools: Optional[List[types.FunctionDeclaration]] = None,
                     json_mode: bool = False, faults: Any = None,
                     meter: Any = None) -> AsyncIterator[Tuple[str, Any]]:
        config = self._config(system, tools, json_mode)
        deadline = time.monotonic() + self.cfg.total_deadline_s
        errors: List[str] = []
        for model, i in self._attempts():
            if faults is not None and getattr(faults, "offline", False):
                # the network drill: every attempt fails as a dropped Wi-Fi would make it fail
                errors.append("%s key %d: network unreachable (drill)" % (model, i + 1))
                await asyncio.sleep(0.05)
                continue
            left = deadline - time.monotonic()
            if left <= 0.5:
                break
            wait = min(self.cfg.first_word_timeout_s, left)
            stream = None
            try:
                stream = await asyncio.wait_for(self._client(i).aio.models.generate_content_stream(
                    model=model, contents=contents, config=config), wait)
                first = await asyncio.wait_for(stream.__anext__(), wait)
            except asyncio.CancelledError:
                await _close(stream)
                raise
            except StopAsyncIteration:
                errors.append("%s: empty answer" % model)
                continue
            except Exception as exc:  # timeout, 429, 503, no network...: the next key or model
                await _close(stream)
                self._failed(model, i, exc)
                errors.append("%s key %d: %s" % (model, i + 1, _short(exc)))
                continue
            # The answer has started: from here on, this model.
            if meter is not None:
                meter["cloud_calls"] = meter.get("cloud_calls", 0) + 1
            usage = None
            parts: List[types.Part] = []
            calls: List[types.FunctionCall] = []
            chunk = first
            finished = False
            pieces = 0
            try:
                while True:
                    usage = getattr(chunk, "usage_metadata", None) or usage
                    cand = chunk.candidates[0] if chunk.candidates else None
                    for p in (cand.content.parts or []) if cand is not None and cand.content else []:
                        parts.append(p)
                        if p.function_call:
                            calls.append(p.function_call)
                        elif p.text and not p.thought:
                            yield "text", p.text
                            pieces += 1
                            if faults is not None and getattr(faults, "drop_stream_after", 0) and \
                                    pieces >= faults.drop_stream_after:
                                faults.drop_stream_after = 0          # one answer only
                                raise ConnectionResetError("connection dropped mid-answer (drill)")
                    try:
                        chunk = await asyncio.wait_for(stream.__anext__(), self.cfg.chunk_timeout_s)
                    except StopAsyncIteration:
                        break
                finished = True
            except (asyncio.CancelledError, GeneratorExit):
                raise
            except Exception as exc:
                raise StreamBroken("%s: %s" % (model, _short(exc))) from exc
            finally:
                if not finished:
                    await _close(stream)
            if meter is not None and usage is not None:
                meter["cloud_tokens_in"] = meter.get("cloud_tokens_in", 0) + int(usage.prompt_token_count or 0)
                meter["cloud_tokens_out"] = meter.get("cloud_tokens_out", 0) + int(usage.candidates_token_count or 0)
            yield "done", Step(types.Content(role="model", parts=parts), calls, model)
            return
        raise LLMUnavailable("no model answered: " + ("; ".join(errors[-3:]) or "deadline passed"))

    async def complete(self, system: str, prompt: str, json_mode: bool = False, faults: Any = None,
                       meter: Any = None) -> str:
        """A whole answer as one string (the history's summary; the memory extractor, as JSON)."""
        out = []
        agen = self.stream(system, [types.Content(role="user", parts=[types.Part(text=prompt)])],
                           json_mode=json_mode, faults=faults, meter=meter)
        try:
            async for kind, value in agen:
                if kind == "text":
                    out.append(value)
        finally:
            await agen.aclose()
        return "".join(out).strip()


    async def embed(self, texts: List[str], task_type: str, model: str = "gemini-embedding-001",
                    dims: int = 768, timeout_s: float = 6.0, faults: Any = None,
                    meter: Any = None) -> List[List[float]]:
        """Embedding vectors for `texts` (memory retrieval), trying each key in turn."""
        if faults is not None and getattr(faults, "offline", False):
            raise LLMUnavailable("no embedding: network unreachable (drill)")
        if meter is not None:
            meter["cloud_embeddings"] = meter.get("cloud_embeddings", 0) + 1
        errors = []
        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dims)
        n = len(self.cfg.keys)
        start, self._next_key = self._next_key, (self._next_key + 1) % n
        for j in range(n):
            i = (start + j) % n
            try:
                r = await asyncio.wait_for(self._client(i).aio.models.embed_content(
                    model=model, contents=texts, config=cfg), timeout_s)
                return [list(e.values) for e in r.embeddings]
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append("key %d: %s" % (i + 1, _short(exc)))
        raise LLMUnavailable("no embedding: " + "; ".join(errors[-2:]))
