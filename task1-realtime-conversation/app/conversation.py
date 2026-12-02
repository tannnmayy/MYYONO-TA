"""One conversation: the turn loop, interruptions, and what reaches the history.

Events in (from the browser): message, stop, interrupt (voice barge-in, with how much was heard), retry.
Events out: turn_start, context, delta, action, reminders, turn_end, error, summary, heard.

Three rules carry the design (the first two from DUET, duet_voice/agent.py and coordinator.py):
1. Epochs. Every message, Stop or barge-in advances the epoch. A reply belongs to the epoch it started in; once
   that is not the current epoch it is over: its task is cancelled, its words are never sent again, and any
   action it planned is refused (actions.Reminders.run).
2. History records what reached the user. A reply the user never saw is not stored, so their next message joins
   the open request; a reply cut off part-way is stored up to where it was cut, marked.
3. One reply at a time per session. A new message ends the running reply before the next one starts, so an older
   answer can never finish after a newer one.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from google.genai import types

from .actions import TOOLS, Reminders
from .config import CONFIG, Config
from .history import History
from .llm import LLM, LLMUnavailable, StreamBroken

log = logging.getLogger("task1.conversation")

SYSTEM = """\
You are a friendly, helpful assistant in a live chat. The user may be typing or speaking, and your reply may be \
read aloud, so write plain text: no markdown, no bullet lists unless asked, short paragraphs. Keep answers brief \
unless the user asks for detail.

How to read the conversation:
- The user's latest turn may hold several messages sent one after another. A later one can correct or replace an \
earlier one ("6 PM... actually, make that 7 PM" means 7 PM). Act only on the final version of what they want, and \
answer everything they asked.
- A reply of yours that ends with [the user interrupted here] or [the user stopped this reply here] was cut off: \
the user saw or heard only the text before the marker. If they ask you to go on, continue from there.
- Lines in parentheses after your replies record actions that really happened.

Reminders: use the tools. Times are 24-hour HH:MM, the user's local time; a time without AM or PM is the next \
such time from now. To change a reminder that already exists, use update_reminder with its id, never a second \
set_reminder. Say an action is done only when its tool result says ok."""

SUMMARY_SYSTEM = "You keep a running summary of a conversation between a user and an assistant."
SUMMARY_PROMPT = """Summary so far:
{previous}

Older turns to fold into it:
{turns}

Write the updated summary in at most 150 words, as plain sentences. Keep: what the user told you about \
themselves and other people, instructions and preferences still in force (if they changed one, keep only the \
latest version), decisions, actions carried out, and open questions. Drop small talk."""


@dataclass
class Reply:
    turn: int                                   # the epoch it started in
    started: float = field(default_factory=time.monotonic)
    task: Optional[asyncio.Task] = None
    shown: str = ""                             # what was actually sent to the user
    first_text: Optional[float] = None
    model: str = ""
    notes: List[str] = field(default_factory=list)     # actions carried out in this reply
    carried: List[str] = field(default_factory=list)   # actions from an earlier reply nobody saw


class Session:
    def __init__(self, sid: str, llm: LLM, cfg: Config = CONFIG) -> None:
        self.id = sid
        self.llm = llm
        self.cfg = cfg
        self.history = History(cfg.history_budget_tokens, cfg.keep_recent_turns)
        self.reminders = Reminders()
        self.epoch = 0
        self.reply: Optional[Reply] = None
        self.socket: Any = None
        self.lock = asyncio.Lock()
        self.carry: List[str] = []       # actions of a reply cut off before the user saw any of it
        self.last_active = time.monotonic()
        self._folding = False
        self._background: set = set()
        cfg.log_dir.mkdir(exist_ok=True)
        self._trace_path = cfg.log_dir / ("%s.jsonl" % sid)

    # -- plumbing ------------------------------------------------------------------------------
    def trace(self, kind: str, **data: Any) -> None:
        with open(self._trace_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), "kind": kind, **data}, default=str) + "\n")

    async def send(self, msg: Dict[str, Any]) -> bool:
        """True if the message reached the browser's connection."""
        if self.socket is None:
            return False
        try:
            await self.socket.send_json(msg)
            return True
        except Exception:   # the browser went away; the reply will be ended by detach()
            return False

    def snapshot(self) -> Dict[str, Any]:
        return {"session": self.id, "epoch": self.epoch, "history": self.history.export(),
                "reminders": self.reminders.export(), "replying": self.reply.turn if self.reply else None}

    # -- events from the browser ---------------------------------------------------------------
    async def user_message(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        async with self.lock:
            self.last_active = time.monotonic()
            t_in = time.monotonic()
            self.epoch += 1                                  # anything planned before this is now outdated
            await self._end_reply("cut_off", t_in)
            turn, joined = self.history.add_user(text)
            self.trace("user", text=text, joined=joined, epoch=self.epoch)
            await self.send({"type": "user", "text": text, "joined": joined, "turn": self.epoch})
            self._start_reply()

    async def stop(self) -> None:
        async with self.lock:
            if self.reply is None:
                return
            t_in = time.monotonic()
            self.epoch += 1
            await self._end_reply("stopped", t_in)

    async def interrupt(self, turn: Optional[int], heard: Optional[int]) -> None:
        """Voice: the user started talking over DUET's voice. `heard`: how many characters of the reply had been
        spoken when they did. Their words come next, as a message."""
        async with self.lock:
            t_in = time.monotonic()
            r = self.reply
            if r is not None and (turn is None or r.turn == turn):
                self.epoch += 1
                await self._end_reply("cut_off", t_in, heard=heard)
            elif turn is not None and heard is not None:
                # the reply had already been written in full; the voice was still reading it out
                t = self.history.cut_heard(int(turn), int(heard))
                if t is not None:
                    self.trace("heard", reply=turn, heard=heard, kept=t.text, status=t.status)
                    await self.send({"type": "heard", "turn": turn, "text": t.text, "status": t.status})

    async def retry(self) -> None:
        async with self.lock:
            if self.reply is None and self.history.open_request():
                self.epoch += 1
                self._start_reply()

    async def detach(self, socket: Any) -> None:
        async with self.lock:
            if self.socket is not socket:
                return
            self.socket = None
            if self.reply is not None:                       # nobody is left to see the rest
                self.epoch += 1
                await self._end_reply("failed", time.monotonic())

    # -- a reply -------------------------------------------------------------------------------
    def _start_reply(self) -> None:
        r = Reply(turn=self.epoch, carried=list(self.carry))
        self.reply = r
        r.task = asyncio.create_task(self._run(r))

    async def _end_reply(self, status: str, t_in: float, heard: Optional[int] = None) -> None:
        """End the running reply (if any) because of a newer event, and record what reached the user."""
        r = self.reply
        if r is None:
            return
        self.reply = None                     # from here on, nothing of r is sent or stored by r itself
        if r.task is not None and not r.task.done():
            r.task.cancel()
            try:
                await r.task
            except BaseException:
                pass
        stop_ms = (time.monotonic() - t_in) * 1000
        seen = r.shown if heard is None else r.shown[:max(0, int(heard))]
        stored = bool(seen.strip()) or status == "stopped"
        if stored:
            self.history.add_assistant(seen.rstrip(), status, r.carried + r.notes, reply=r.turn)
            self.carry = []
        else:
            # Nothing reached the user: the request stays open (their next words join it), and any action this
            # reply carried out is still reported to the next one.
            self.carry = r.carried + r.notes
        self.trace("reply_end", turn=r.turn, status=status, shown=r.shown, kept=seen if stored else None,
                   stop_ms=round(stop_ms, 1))
        await self.send({"type": "turn_end", "turn": r.turn, "status": status, "stored": stored,
                         "kept_chars": len(seen) if stored else 0, "stop_ms": round(stop_ms, 1)})

    def _system(self, r: Reply) -> str:
        now = dt.datetime.now()
        parts = [SYSTEM, "Now: %s, %s." % (now.strftime("%A %d %B %Y"), now.strftime("%H:%M"))]
        if self.history.summary:
            parts.append("Summary of the earlier conversation (older turns, folded away):\n" + self.history.summary)
        if r.carried:
            parts.append("Already carried out after the user's earlier words, before they saw any reply (this "
                         "really happened; if their latest words change it, update it, do not add another):\n"
                         + "\n".join(r.carried))
        if self.reminders.items:
            parts.append("The user's reminders now: " + json.dumps(self.reminders.export()))
        return "\n\n".join(parts)

    def _contents(self) -> List[types.Content]:
        return [types.Content(role="user" if role == "user" else "model", parts=[types.Part(text=text)])
                for role, text in self.history.messages()]

    async def _delta(self, r: Reply, text: str) -> None:
        if self.reply is not r:              # an ended reply's late words are never shown
            return
        if await self.send({"type": "delta", "turn": r.turn, "text": text}):
            if r.first_text is None:
                r.first_text = time.monotonic()
            r.shown += text

    async def _run(self, r: Reply) -> None:
        system, contents = self._system(r), self._contents()
        await self.send({"type": "turn_start", "turn": r.turn})
        await self.send({"type": "context", "turn": r.turn, "system": system,
                         "messages": [{"role": role, "text": text} for role, text in self.history.messages()],
                         "tokens": self.history.tokens(), "budget": self.history.budget_tokens})
        try:
            for _ in range(self.cfg.max_tool_steps):
                result = None
                agen = self.llm.stream(system, contents, TOOLS)
                try:
                    async for kind, value in agen:
                        if kind == "text":
                            await self._delta(r, value)
                        else:
                            result = value
                finally:
                    await agen.aclose()
                r.model = result.model
                if not result.calls:
                    break
                contents.append(result.content)
                responses = []
                for call in result.calls:
                    args = dict(call.args or {})
                    out = self.reminders.run(call.name, args, planned_in=r.turn, current=self.epoch)
                    if out.get("status") == "ok" and out.get("note"):
                        r.notes.append("action: " + out["note"])
                    self.trace("action", turn=r.turn, tool=call.name, args=args, result=out)
                    await self.send({"type": "action", "turn": r.turn, "name": call.name, "args": args, "result": out})
                    if out.get("status") == "ok" and call.name != "list_reminders":
                        await self.send({"type": "reminders", "items": self.reminders.export()})
                    responses.append(types.Part.from_function_response(name=call.name, response={"result": out}))
                contents.append(types.Content(role="user", parts=responses))
        except asyncio.CancelledError:
            raise
        except (LLMUnavailable, StreamBroken) as exc:
            await self._failed(r, exc)
            return
        await self._finished(r)

    async def _finished(self, r: Reply) -> None:
        if self.reply is not r:
            return
        if not r.shown.strip() and not r.notes:
            await self._failed(r, LLMUnavailable("the model returned an empty answer"))
            return
        self.reply = None
        self.history.add_assistant(r.shown, "complete", r.carried + r.notes, reply=r.turn)
        self.carry = []
        done = time.monotonic()
        timing = {"first_text_s": round(r.first_text - r.started, 2) if r.first_text else None,
                  "total_s": round(done - r.started, 2), "model": r.model}
        self.trace("reply_end", turn=r.turn, status="complete", text=r.shown, **timing)
        await self.send({"type": "turn_end", "turn": r.turn, "status": "complete", **timing})
        self._fold_soon()

    async def _failed(self, r: Reply, exc: Exception) -> None:
        if self.reply is not r:
            return
        self.reply = None
        broken = isinstance(exc, StreamBroken) and bool(r.shown.strip())
        if broken:
            self.history.add_assistant(r.shown, "failed", r.carried + r.notes, reply=r.turn)
            self.carry = []
            text = "The connection to the model dropped part-way; what you see is all that arrived. Ask me to go on."
        else:
            self.carry = r.carried + r.notes      # the request stays open
            text = ("I couldn't get an answer from the language model just now. Your message is kept: press "
                    "Retry, or add to it.")
        log.warning("reply %d failed: %s", r.turn, exc)
        self.trace("reply_end", turn=r.turn, status="failed", error=str(exc), shown=r.shown)
        await self.send({"type": "turn_end", "turn": r.turn, "status": "failed", "stored": broken})
        await self.send({"type": "error", "turn": r.turn, "text": text, "retry": not broken, "detail": str(exc)[:300]})

    # -- keeping the history bounded -------------------------------------------------------------
    def _fold_soon(self) -> None:
        """After a reply, off the critical path: fold the oldest turns into the summary if over budget."""
        if self._folding or not self.history.foldable():
            return
        self._folding = True
        task = asyncio.create_task(self._fold())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _fold(self) -> None:
        turns = self.history.foldable()
        ids = [t.id for t in turns]
        text = "\n".join("%s: %s" % ("User" if t.role == "user" else "Assistant", t.rendered()) for t in turns)
        try:
            summary = await asyncio.wait_for(self.llm.complete(
                SUMMARY_SYSTEM, SUMMARY_PROMPT.format(previous=self.history.summary or "(none yet)", turns=text)), 45)
            ok = bool(summary)
        except Exception as exc:     # summarising is a nicety: on failure the oldest turns are simply dropped
            log.warning("summary failed, dropping %d old turns: %s", len(ids), exc)
            summary, ok = self.history.summary, False
        finally:
            self._folding = False
        self.history.fold(ids, summary)
        self.trace("fold", turns=len(ids), ok=ok, summary=summary)
        await self.send({"type": "summary", "folded": len(ids), "ok": ok, "summary": summary,
                         "tokens": self.history.tokens()})


class Sessions:
    """Every live conversation, by id. In memory: a server restart forgets them (lasting memory is Task 3)."""

    def __init__(self, llm: LLM, cfg: Config = CONFIG) -> None:
        self.llm, self.cfg = llm, cfg
        self.items: Dict[str, Session] = {}

    def get(self, sid: Optional[str]) -> Session:
        now = time.monotonic()
        for k, s in list(self.items.items()):
            if s.socket is None and s.reply is None and now - s.last_active > self.cfg.session_idle_s:
                del self.items[k]
        if sid and sid in self.items:
            return self.items[sid]
        s = Session(sid or uuid.uuid4().hex[:12], self.llm, self.cfg)
        self.items[s.id] = s
        return s
