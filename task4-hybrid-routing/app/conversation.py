"""One conversation: the turn loop, interruptions, and every action through the coordinator.

Events in (from the browser): message, stop, interrupt (voice barge-in, with how much was heard), retry,
activity (typing or speaking, on/off), drill (fault switches).
Events out: turn_start, context, delta, action (the action timeline), reminders, outbox, turn_end, error,
summary, heard.

Task 1's rules stay:
1. Epochs (now kept by the coordinator). Every message, Stop or barge-in advances the epoch; a reply and the
   actions it planned belong to the epoch they started in.
2. History records what reached the user. A reply nobody saw is not stored: the next message joins the open request.
3. One reply at a time per conversation.
Task 2 adds, in app/coordinator.py: the commit hold, typing/speaking pausing actions, the ledger, idempotency keys
and the retry policy; and here, the "change it, don't add a second one" guard (_guard).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from google.genai import types

from .actions import KIND, TOOLS, Executor
from .config import CONFIG, Config
from .coordinator import ONCE, Coordinator, Record
from .history import History
from .llm import LLM, LLMUnavailable, StreamBroken
from .memory import EXTRACT_PROMPT, EXTRACT_SYSTEM, MemoryStore, describe, expiry, parse_ops, retrieve, stated
from .coordinator import IDEMPOTENT
from .local_llm import LocalLLM, LocalUnavailable
from .router import LOCAL_SYSTEM, LOCAL_TOOLS, Decision, confirm, decide, reply_ok, vet
from .store import Store

log = logging.getLogger("task4.conversation")

# Said when a request needs the cloud model and it cannot be reached (DUET's offline line)
OFFLINE_LINE = ("I can't reach the cloud model right now, so I can't do that one properly. Simple things, like "
                "reminders, still work on this device.")
PRIVATE_LINE = ("This looks private, so I'm keeping it on this computer, but the on-device model can't help with "
                "this one. Turn off Private mode if you want the cloud model to answer.")
# only messages that say something about the user are worth a memory update (a cloud call): "hi" is not
_PERSONAL = re.compile(r"\b(i|i'm|i am|i've|i'll|my|me|mine|we|our|us)\b", re.I)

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
- Lines in parentheses after your replies record actions that really happened, or whose outcome is unknown.

Actions: use the tools. Reminder times are 24-hour HH:MM, the user's local time; a time without AM or PM is the \
next such time from now. To change a reminder that already exists, use update_reminder with its id, never a second \
set_reminder. Say an action is done only when its tool result says ok. If a result says the outcome is unknown, do \
not try again: tell the user it may or may not have happened and that you did not repeat it. If an action failed, \
say so plainly. If a result says it was not carried out because the user said something new, do nothing more \
about it."""

SUMMARY_SYSTEM = "You keep a running summary of a conversation between a user and an assistant."
SUMMARY_PROMPT = """Summary so far:
{previous}

Older turns to fold into it:
{turns}

Write the updated summary in at most 150 words, as plain sentences. Keep: what the user told you about \
themselves and other people, instructions and preferences still in force (if they changed one, keep only the \
latest version), decisions, actions carried out, and open questions. Drop small talk."""


# A question about an action ("Should I set a reminder for 7?") is not a request for it. A polite request ("Can you
# remind me at 7?") is.
_QUESTION_ONLY = re.compile(r"^\W*(should|shall|is|are|was|were|do|does|did|would it|will it|what if|why|how about)\b",
                            re.I)
_POLITE_REQUEST = re.compile(r"^\W*(can|could|would|will)\s+(you|u)\b|^\W*please\b", re.I)


def asks_only(open_request: str) -> bool:
    last = (open_request or "").strip().split("\n")[-1]
    return bool(_QUESTION_ONLY.search(last)) and not _POLITE_REQUEST.search(last)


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
    route: Optional[Decision] = None                   # where this turn is answered, and why (Task 4)
    private: bool = False                              # nothing of this turn may leave the device


def for_model(rec: Record) -> Dict[str, Any]:
    """What the model is told about one action, from its record."""
    if rec.outcome == "done":
        out = dict(rec.result) if isinstance(rec.result, dict) else {"status": "ok", "result": rec.result}
        if out.pop("deduplicated", False):
            out["note"] = (out.get("note", "") + " (a retry after a lost reply: it was done once, not twice)").strip()
        return out
    if rec.outcome == "not_repeated":
        return {"status": "already_done", "note": "this exact action already ran for this request; not repeated",
                "result": rec.result}
    if rec.outcome == "unknown":
        return {"status": "unknown_outcome", "error": rec.error,
                "instruction": "it may or may not have happened. Do not try again. Tell the user that, and that "
                               "you did not repeat it, so they can check."}
    if rec.outcome == "never_ran":
        return {"status": "not_executed", "reason": "the user said something new before it ran"}
    return {"status": "error", "error": rec.error or (rec.result or {}).get("error", "failed"),
            "instruction": "tell the user this did not happen and what they can do"}


class Session:
    def __init__(self, sid: str, llm: LLM, store: Store, memory: MemoryStore, user: str,
                 cfg: Config = CONFIG, local: Optional[LocalLLM] = None) -> None:
        self.id = sid
        self.user = user                  # memory belongs to the user, across conversations
        self.llm = llm
        self.cfg = cfg
        self.store = store
        self.memory = memory
        self.clock_offset_s = 0.0         # the "time travel" drill: pretend it is later (temporary facts expire)
        self.mem_cursor = 0               # the last history turn the memory extractor has fully handled
        self._extracting = False
        self._extract_again = False
        self.pending_confirms: List[Dict[str, Any]] = []   # contradictions to ask about, never overwritten
        self.mem_used: List[Dict[str, Any]] = []           # what the last reply was given
        # -- hybrid routing (Task 4) --
        self.local = local or LocalLLM(cfg.local_base_url, cfg.local_model, cfg.local_timeout_s)
        self.private_mode = False
        self.cloud_down_until = 0.0       # the cloud failed: route around it until then (a circuit breaker)
        self.meter: Dict[str, int] = {"turns_local": 0, "turns_cloud": 0, "turns_private": 0, "handovers": 0,
                                      "local_calls": 0, "local_tokens_in": 0, "local_tokens_out": 0,
                                      "cloud_calls": 0, "cloud_tokens_in": 0, "cloud_tokens_out": 0,
                                      "cloud_embeddings": 0, "vetoed_plans": 0}
        self.history = History(cfg.history_budget_tokens, cfg.keep_recent_turns)
        self.coord = Coordinator(sid, cfg.hold_s, cfg.revising_hold_s, cfg.dangling_hold_s,
                                 cfg.activity_timeout_s, cfg.activity_max_s, cfg.action_timeout_s,
                                 emit=self._timeline)
        self.executor = Executor(store, sid, memory=memory, llm=llm, user=user, now=self.now)
        self.executor.meter = self.meter

        self.reply: Optional[Reply] = None
        self.socket: Any = None
        self.lock = asyncio.Lock()
        self.carry: List[str] = []       # actions of a reply cut off before the user saw any of it
        self.last_active = time.monotonic()
        self._folding = False
        self._background: set = set()
        cfg.log_dir.mkdir(exist_ok=True)
        self._trace_path = cfg.log_dir / ("%s.jsonl" % sid)

    @property
    def epoch(self) -> int:
        return self.coord.epoch

    def now(self) -> float:
        return time.time() + self.clock_offset_s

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

    def _timeline(self, ev: Dict[str, Any]) -> None:
        """An action event from the coordinator: logged, and shown on the page's action timeline."""
        self.trace("action", **ev)
        task = asyncio.ensure_future(self.send(ev))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def snapshot(self) -> Dict[str, Any]:
        return {"session": self.id, "user": self.user, "epoch": self.epoch, "history": self.history.export(),
                "memories": [m for m, _ in self.memory.live(self.user, self.now())],
                "memory_log": self.memory.everything(self.user), "pending_confirms": list(self.pending_confirms),
                "observations": self.memory.observations(self.user, self.now()),
                "memory_used": list(self.mem_used), "memory_cursor": self.mem_cursor,
                "meter": dict(self.meter), "private_mode": self.private_mode,
                "reminders": self.store.reminders(self.id), "outbox": self.store.outbox(self.id),
                "stored_actions": self.store.actions(self.id),
                "actions": [r.export() for r in self.coord.records], "drills": self.executor.faults.export(),
                "replying": self.reply.turn if self.reply else None}

    # -- events from the browser ---------------------------------------------------------------
    async def user_message(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        async with self.lock:
            self.last_active = time.monotonic()
            t_in = time.monotonic()
            self.coord.bump()                                # anything planned before this is now outdated
            await self._end_reply("cut_off", t_in)
            turn, joined = self.history.add_user(text)
            self.coord.heard(turn.text, request=turn.id)
            self.trace("user", text=text, joined=joined, epoch=self.epoch)
            await self.send({"type": "user", "text": text, "joined": joined, "turn": self.epoch})
            self._start_reply()

    async def stop(self) -> None:
        async with self.lock:
            if self.reply is None:
                return
            t_in = time.monotonic()
            self.coord.bump()
            await self._end_reply("stopped", t_in)

    async def interrupt(self, turn: Optional[int], heard: Optional[int]) -> None:
        """Voice: the user started talking over the reply. `heard`: how many characters had been spoken."""
        async with self.lock:
            t_in = time.monotonic()
            r = self.reply
            if r is not None and (turn is None or r.turn == turn):
                self.coord.bump()
                await self._end_reply("cut_off", t_in, heard=heard)
            elif turn is not None and heard is not None:
                t = self.history.cut_heard(int(turn), int(heard))
                if t is not None:
                    self.trace("heard", reply=turn, heard=heard, kept=t.text, status=t.status)
                    await self.send({"type": "heard", "turn": turn, "text": t.text, "status": t.status})

    def activity(self, on: bool, source: str = "") -> None:
        """Typing or speaking: pauses actions (never voids them)."""
        self.coord.activity(bool(on))

    async def drill(self, msg: Dict[str, Any]) -> None:
        f = self.executor.faults
        if "delay_s" in msg:
            f.delay_s = max(0.0, min(20.0, float(msg["delay_s"] or 0)))
        if "lose_reply" in msg:
            f.lose_reply = max(0, int(msg["lose_reply"] or 0))
        if "refuse" in msg:
            f.refuse = max(0, int(msg["refuse"] or 0))
        if "offline" in msg:
            f.offline = bool(msg["offline"])
        if "drop_stream_after" in msg:
            f.drop_stream_after = max(0, int(msg["drop_stream_after"] or 0))
        if "repeat_calls" in msg:
            f.repeat_calls = bool(msg["repeat_calls"])
        if "local_off" in msg:
            f.local_off = bool(msg["local_off"])
        if "clock_offset_days" in msg:       # time travel: temporary facts expire as they would
            self.clock_offset_s = max(0.0, min(60.0, float(msg["clock_offset_days"] or 0))) * 86400
            await self.send_memories()
        self.trace("drill", **f.export())
        await self.send({"type": "drills", **f.export()})

    async def set_private(self, on: bool) -> None:
        self.private_mode = bool(on)
        self.trace("private_mode", on=self.private_mode)
        await self.send({"type": "private", "on": self.private_mode})

    async def retry(self) -> None:
        async with self.lock:
            if self.reply is None and self.history.open_request():
                self.coord.bump()
                self._start_reply()

    async def detach(self, socket: Any) -> None:
        async with self.lock:
            if self.socket is not socket:
                return
            self.socket = None
            if self.reply is not None:                       # nobody is left to see the rest
                self.coord.bump()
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
            self.history.add_assistant(seen.rstrip(), status, r.carried + r.notes, reply=r.turn, private=r.private)
            self.carry = []
            self._extract_soon()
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
        reminders = self.store.reminders(self.id)
        if reminders:
            parts.append("The user's reminders now: " + json.dumps(reminders))
        if self.mem_used:
            parts.append("What you remember about the user from earlier conversations. Use it when it is relevant; "
                         "do not recite it unprompted. Temporary facts hold only until their end. If the user says "
                         "something different now, their latest words win:\n"
                         + "\n".join(describe(m, self.now()) for m in self.mem_used))
        if self.pending_confirms:
            asks = self.pending_confirms[:2]
            self.pending_confirms = self.pending_confirms[2:]
            parts.append("Something the user just said contradicts what you remember. Do not change the memory "
                         "yourself; at the end of your reply, ask them briefly: " + " ".join(
                             "%s (remembered: %s; they said: %s)" % (a.get("question") or "Should I update that?",
                                                                    a.get("stored"), a.get("heard")) for a in asks))
        return "\n\n".join(parts)

    def _contents(self) -> List[types.Content]:
        """The conversation for the CLOUD model: private turns are placeholders, now and later."""
        return [types.Content(role="user" if role == "user" else "model", parts=[types.Part(text=text)])
                for role, text in self.history.messages(redact=True)]

    async def _delta(self, r: Reply, text: str) -> None:
        if self.reply is not r:              # an ended reply's late words are never shown
            return
        if await self.send({"type": "delta", "turn": r.turn, "text": text}):
            if r.first_text is None:
                r.first_text = time.monotonic()
            r.shown += text

    def _guard(self, tool: str, args: Dict[str, Any], epoch: int) -> Tuple[str, Dict[str, Any]]:
        """"Change it, don't add a second one", in code: a set_reminder for a reminder that an *earlier plan of this
        same request* already set (the user corrected it after it ran, before any reply reached them) becomes an
        update of that reminder. Two reminders asked for in one plan ("at 8 and at 20") are left alone."""
        if tool != "set_reminder":
            return tool, args
        text = " ".join(str(args.get("text") or "").lower().split())
        for rec in reversed(self.coord.records):
            if rec.request != self.coord.request or rec.epoch >= epoch or rec.outcome != "done":
                continue
            made = (rec.result or {}).get("reminder") if isinstance(rec.result, dict) else None
            if rec.tool in ("set_reminder", "update_reminder") and made and \
                    " ".join(str(made.get("text", "")).lower().split()) == text:
                new = {"reminder_id": made["id"], "time": args.get("time")}
                self.trace("guard", turned=tool, into="update_reminder", args=new)
                return "update_reminder", new
        return tool, args

    async def _recall(self, on_device: bool = False) -> List[Dict[str, Any]]:
        """The memories relevant to the open request (Task 3). On-device turns use keywords: no network."""
        query = self.history.open_request() or ""
        try:
            used, mode = await retrieve(self.memory, self.llm, self.user, query, self.now(),
                                        faults=self.executor.faults, on_device=on_device, meter=self.meter)
        except Exception as exc:          # memory is a help, never a reason not to answer
            log.warning("memory retrieval failed: %s", exc)
            used, mode = [], "failed"
        self.mem_used = [{**m, "score": score, "why": why} for m, score, why in used]
        await self.send({"type": "memory_used", "mode": mode, "items": self.mem_used})
        return self.mem_used

    # -- Task 4: which model answers --------------------------------------------------------------
    def cloud_up(self) -> bool:
        return not self.executor.faults.offline and time.monotonic() >= self.cloud_down_until

    async def _route(self) -> Decision:
        local_up = not self.executor.faults.local_off and await self.local.available()
        return decide(self.history.open_request(), private_mode=self.private_mode, local_up=local_up,
                      cloud_up=self.cloud_up())

    async def _announce(self, r: Reply, d: Decision) -> None:
        r.route = d
        self.trace("route", turn=r.turn, **d.export())
        await self.send({"type": "route", "turn": r.turn, **d.export()})

    def _local_history(self) -> List[Dict[str, str]]:
        """The recent conversation for the small model, without the open request. Exchanges in which an action ran
        are left out: a small model shown "Remind me…" / "Done." imitates the words instead of acting (DUET,
        measured 21 Oct 2026: 0 of 5 actions with such a history, 5 of 5 without)."""
        turns = self.history.turns[:-1] if self.history.open_request() else list(self.history.turns)
        out: List[Dict[str, str]] = []
        for i, t in enumerate(turns):
            acted = t.role == "assistant" and t.notes
            follows_act = t.role == "user" and i + 1 < len(turns) and turns[i + 1].notes
            if not acted and not follows_act:
                out.append({"role": "user" if t.role == "user" else "assistant", "content": t.rendered()})
        return out[-6:]

    async def _say(self, r: Reply, text: str) -> None:
        await self._delta(r, text)

    async def _run_local(self, r: Reply, d: Decision):
        """One call to the on-device model. Returns (True, '') when it answered, (False, why) to hand the turn to
        the cloud, (None, '') if the user said something new meanwhile."""
        words = self.history.open_request()
        now = dt.datetime.fromtimestamp(self.now())
        system = LOCAL_SYSTEM + "\n\nNow: %s." % now.strftime("%A %d %B %Y, %H:%M")
        if self.history.summary:
            system += "\n\nEarlier in this conversation: " + self.history.summary
        if self.mem_used:
            system += "\n\nWhat you know about the user:\n" + "\n".join(describe(m, self.now()) for m in self.mem_used)
        if d.degraded:
            system += ("\n\nThe cloud model cannot be reached right now. Answer questions as well as you can, "
                       "briefly; call ask_cloud only for something you cannot answer at all.")
        messages = [{"role": "system", "content": system}] + self._local_history() + [{"role": "user", "content": words}]
        await self.send({"type": "context", "turn": r.turn, "system": "[on-device] " + system,
                         "messages": [{"role": m["role"], "text": m["content"]} for m in messages[1:]],
                         "tokens": self.history.tokens(), "budget": self.history.budget_tokens})
        try:
            # tool_choice stays "auto": "required" (grammar-constrained) took over 4 s on Qwen3-4B, measured; calls a
            # small model writes as text are salvaged instead (local_llm.salvage_calls)
            from .router import small_talk
            rep = await self.local.chat(messages, LOCAL_TOOLS, tool_choice="none" if small_talk(words) else "auto")
        except LocalUnavailable as exc:
            return False, str(exc)
        self.meter["local_calls"] += 1
        self.meter["local_tokens_in"] += rep.usage.get("input", 0)
        self.meter["local_tokens_out"] += rep.usage.get("output", 0)
        r.model = "on-device " + self.local.model
        self.trace("local", text=rep.text, calls=rep.calls, seconds=round(rep.seconds, 2))
        if rep.calls:
            for name, args in rep.calls:
                if name == "ask_cloud":
                    return False, "the on-device model handed it up (%s)" % str(args.get("reason", ""))[:80]
            plans = []
            for name, args in rep.calls:
                ok, why, clean = vet(name, args, words, now)
                self.trace("vet", tool=name, args=args, ok=ok, why=why, clean=clean)
                if not ok:
                    self.meter["vetoed_plans"] += 1
                    await self.send({"type": "vet", "turn": r.turn, "tool": name, "args": args, "ok": False, "why": why})
                    return False, "a plan the checks refused: " + why
                plans.append((name, clean))
            said = []
            for name, args in plans:
                rec = await self.coord.execute(name, args, KIND.get(name, ONCE), r.turn,
                                               lambda key, t=name, a=args: self.executor.run(t, a, key))
                if rec.outcome == "never_ran" and self.reply is not r:
                    return None, ""
                note = (rec.result or {}).get("note") if isinstance(rec.result, dict) else None
                if rec.outcome == "done" and note and name != "list_reminders":
                    r.notes.append("action: " + note)
                elif rec.outcome == "unknown":
                    r.notes.append("action outcome unknown, not repeated: %s %s" % (name, json.dumps(args)))
                if rec.outcome in ("done", "unknown") and name != "list_reminders":
                    await self.send({"type": "reminders", "items": self.store.reminders(self.id),
                                     "outbox": self.store.outbox(self.id)})
                said.append(confirm(name, rec.outcome, rec.result))     # the reply, from the action's own result
            await self._say(r, " ".join(said))
            return True, ""
        from .router import _REMINDER_REQUEST
        if _REMINDER_REQUEST.search(words):
            # the words ask for an action and the device answered in words: it did not act (DUET: a reply that
            # should have been an action is handed on, never shown)
            return False, "the on-device model answered a request for an action without acting"
        bad = reply_ok(rep.text, words)
        if bad and not (d.degraded and rep.text and "long" in bad):
            return False, "the on-device reply did not pass the checks: " + bad
        text = rep.text + ("\n\n(Answered on this device: the cloud model can't be reached right now.)"
                           if d.degraded else "")
        await self._say(r, text)
        return True, ""

    async def _run(self, r: Reply) -> None:
        d = await self._route()
        r.private = d.private
        if d.private:
            self.history.mark_private()
        await self.send({"type": "turn_start", "turn": r.turn})
        await self._announce(r, d)
        if d.where == "none":
            await self._failed(r, LLMUnavailable(d.why),
                               text=PRIVATE_LINE if d.private else "Neither the on-device model nor the cloud model "
                               "can be reached right now. Your message is kept: press Retry.")
            return
        if d.where == "local":
            await self._recall(on_device=True)
            done, why = await self._run_local(r, d)
            if done is None:
                return
            if done:
                await self._finished(r)
                return
            self.meter["handovers"] += 1
            if d.private:                          # a private turn never goes to the cloud, not even handed over
                await self._say(r, PRIVATE_LINE)
                await self._finished(r)
                return
            if not self.cloud_up():
                await self._say(r, OFFLINE_LINE)
                await self._finished(r)
                return
            await self._announce(r, Decision("cloud", "handed over: " + why))
        await self._run_cloud(r)

    async def _run_cloud(self, r: Reply) -> None:
        await self._recall(on_device=False)
        system, contents = self._system(r), self._contents()
        await self.send({"type": "context", "turn": r.turn, "system": system,
                         "messages": [{"role": role, "text": text} for role, text in self.history.messages(redact=True)],
                         "tokens": self.history.tokens(), "budget": self.history.budget_tokens})
        try:
            for _ in range(self.cfg.max_tool_steps):
                result = None
                agen = self.llm.stream(system, contents, TOOLS, faults=self.executor.faults, meter=self.meter)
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
                    asked = dict(call.args or {})
                    tool, args = self._guard(call.name, asked, r.turn)
                    if tool in ("set_reminder", "send_message") and asks_only(self.history.open_request()):
                        # "Should I set a reminder for 7?" is a question, not a request (measured 2 Dec 2026: the
                        # cloud model set it anyway). Answer and offer; act only on the user's yes.
                        self.trace("question_guard", tool=tool, args=args)
                        responses.append(types.Part.from_function_response(name=call.name, response={"result": {
                            "status": "not_executed", "reason": "the user asked a question, not for this action: "
                            "answer it, and offer to do it; act only if they say yes"}}))
                        continue
                    rec = await self.coord.execute(
                        tool, args, KIND.get(tool, ONCE), r.turn,
                        lambda key, t=tool, a=args: self.executor.run(t, a, key))
                    if self.executor.faults.repeat_calls and rec.outcome != "never_ran":
                        # the drill: the model asks for the same action a second time
                        await self.coord.execute(tool, dict(args), KIND.get(tool, ONCE), r.turn,
                                                 lambda key, t=tool, a=args: self.executor.run(t, a, key))
                    if rec.outcome == "never_ran" and self.reply is not r:
                        return                       # the user said something new: this reply is over
                    out = for_model(rec)
                    note = (rec.result or {}).get("note") if isinstance(rec.result, dict) else None
                    if rec.outcome == "done" and note and rec.tool != "list_reminders":
                        r.notes.append("action: " + note)
                    elif rec.outcome == "unknown":
                        r.notes.append("action outcome unknown, not repeated: %s %s" % (tool, json.dumps(args)))
                    if rec.outcome in ("done", "unknown") and rec.tool != "list_reminders":
                        await self.send({"type": "reminders", "items": self.store.reminders(self.id),
                                         "outbox": self.store.outbox(self.id)})
                    responses.append(types.Part.from_function_response(name=call.name, response={"result": out}))
                contents.append(types.Content(role="user", parts=responses))
        except asyncio.CancelledError:
            raise
        except (LLMUnavailable, StreamBroken) as exc:
            if isinstance(exc, LLMUnavailable):
                # The cloud did not answer: route around it for a while (a circuit breaker), and let the device
                # try this turn, if nothing of it has happened yet (Task 4: reliability).
                self.cloud_down_until = time.monotonic() + self.cfg.cloud_cooldown_s
                if not r.shown and not r.notes and not self.executor.faults.local_off and await self.local.available():
                    d = Decision("local", "the cloud did not answer: on-device fallback", degraded=True)
                    await self._announce(r, d)
                    done, _ = await self._run_local(r, d)
                    if done is None:
                        return
                    if done:
                        await self._finished(r)
                        return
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
        self.history.add_assistant(r.shown, "complete", r.carried + r.notes, reply=r.turn, private=r.private)
        self.carry = []
        where = r.route.where if r.route else "cloud"
        self.meter["turns_private" if r.private else "turns_local" if where == "local" else "turns_cloud"] += 1
        done = time.monotonic()
        timing = {"first_text_s": round(r.first_text - r.started, 2) if r.first_text else None,
                  "total_s": round(done - r.started, 2), "model": r.model, "where": where,
                  "why": r.route.why if r.route else "", "private": r.private}
        self.trace("reply_end", turn=r.turn, status="complete", text=r.shown, **timing)
        await self.send({"type": "turn_end", "turn": r.turn, "status": "complete", **timing})
        await self.send({"type": "meter", **self.meter})
        self._fold_soon()
        self._extract_soon()

    async def _failed(self, r: Reply, exc: Exception, text: str = "") -> None:
        if self.reply is not r:
            return
        self.reply = None
        broken = isinstance(exc, StreamBroken) and bool(r.shown.strip())
        if broken:
            self.history.add_assistant(r.shown, "failed", r.carried + r.notes, reply=r.turn, private=r.private)
            self.carry = []
            text = "The connection to the model dropped part-way; what you see is all that arrived. Ask me to go on."
        else:
            self.carry = r.carried + r.notes      # the request stays open
            text = text or ("I couldn't get an answer from the language model just now. Your message is kept: press "
                            "Retry, or add to it.")
        log.warning("reply %d failed: %s", r.turn, exc)
        self.trace("reply_end", turn=r.turn, status="failed", error=str(exc), shown=r.shown)
        await self.send({"type": "turn_end", "turn": r.turn, "status": "failed", "stored": broken})
        await self.send({"type": "error", "turn": r.turn, "text": text, "retry": not broken, "detail": str(exc)[:300]})

    # -- memory (Task 3): what to remember, after each reply ----------------------------------------
    async def send_memories(self) -> None:
        await self.send({"type": "memories", "items": [m for m, _ in self.memory.live(self.user, self.now())],
                         "pending": list(self.pending_confirms),
                         "observing": self.memory.observations(self.user, self.now())})

    async def forget_by_id(self, mem_id: int) -> None:
        if self.memory.delete(self.user, int(mem_id), self.now()):
            self.trace("memory_deleted", id=mem_id)
        await self.send_memories()

    def _extract_soon(self) -> None:
        if self._extracting:
            self._extract_again = True     # it runs once more when the current one ends
            return
        self._extracting = True
        task = asyncio.create_task(self._extract_loop())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _extract_loop(self) -> None:
        try:
            while True:
                self._extract_again = False
                try:
                    await self._extract()
                except Exception:          # a bug here must never pass silently, nor stop the conversation
                    log.exception("memory update failed")
                    self.trace("memory_extract", ok=False, error="crashed (see server log)")
                if not self._extract_again:
                    break
        finally:
            self._extracting = False

    async def _extract(self) -> None:
        """Read the exchanges since the last successful update and change the memory accordingly. The writes are
        actions through the coordinator: if the user says something new before they run, none is applied and the
        cursor stays, so the next update reads those words together with the new ones (as DUET re-plans)."""
        turns = self.history.turns
        new = [t for t in turns if t.id > self.mem_cursor]
        last_reply = max((i for i, t in enumerate(new) if t.role == "assistant"), default=-1)
        new = new[:last_reply + 1]
        if not any(t.role == "user" for t in new):
            return
        said = [t.text for t in new if t.role == "user" and not t.private]
        from .router import _REMINDER_REQUEST, small_talk
        if not any(len(x.split()) >= 3 and not small_talk(x) and not _REMINDER_REQUEST.search(x) for x in said):
            # Only small talk, errands (a reminder says nothing about who the user is: the extractor's own rules say
            # the same) or private words: no cloud call at all (Task 4: cost, privacy). Anything else is read: the
            # subjects someone asks about are exactly what memory learns from ("what does a Python dict look like?").
            self.mem_cursor = new[-1].id
            await self.send_memories()
            return
        epoch = self.coord.epoch
        context = [t for t in turns if t.id <= self.mem_cursor][-4:]
        fmt = lambda ts: "\n".join("%s: %s" % ("User" if t.role == "user" else "Assistant", t.rendered(redact=True))
                                   for t in ts)
        live = [m for m, _ in await asyncio.to_thread(self.memory.live, self.user, self.now())]
        prompt = EXTRACT_PROMPT.format(
            now=dt.datetime.fromtimestamp(self.now()).strftime("%A %d %B %Y %H:%M"),
            memories="\n".join("%s: %s (%s)" % (m["key"], m["value"], m["kind"]) for m in live) or "(empty)",
            context=fmt(context) or "(none)", new=fmt(new),
            observations="\n".join("%s: %s (%d of %d conversations)" % (o["key"], o["value"], o["seen"], o["needed"])
                                   for o in self.memory.observations(self.user, self.now())) or "(none)")
        try:
            ops = parse_ops(await asyncio.wait_for(self.llm.complete(
                EXTRACT_SYSTEM, prompt, json_mode=True, faults=self.executor.faults, meter=self.meter), 40))
        except Exception as exc:          # the next update covers these words too: the cursor did not move
            log.warning("memory extraction failed: %s", exc)
            self.trace("memory_extract", ok=False, error=str(exc)[:200])
            return
        self.trace("memory_extract", ok=True, ops=ops)
        for op in ops:
            if op["op"] == "confirm":
                item = {k: op.get(k) for k in ("key", "stored", "heard", "question")}
                if item not in self.pending_confirms:
                    self.pending_confirms.append(item)
                await self.send({"type": "memory_confirm", **item})
                continue
            if op["op"] == "observe" and stated(str(op.get("evidence") or "")):
                op = {**op, "op": "set", "kind": "persistent"}   # said outright: long-term at once (memory.stated)
            if op["op"] == "observe":
                # a pattern noticed in this conversation: short-term, until seen in enough separate conversations
                tool, args = "observe", {"key": op["key"], "value": str(op.get("value", "")), "conversation": self.id,
                                         "source": str(op.get("evidence") or "")[:300]}
            elif op["op"] == "forget":
                tool, args = "forget_memory", {"key": op["key"]}
            else:
                tool = "remember"
                kind = op.get("kind") if op.get("kind") in ("persistent", "temporary") else "temporary"
                args = {"key": op["key"], "value": str(op.get("value", "")), "kind": kind,
                        "source": str(op.get("evidence") or "")[:300]}
                if kind == "temporary":
                    args["expires_at"] = expiry(op, self.now())
                    if args["expires_at"] is None:
                        continue              # already over: nothing to remember
            rec = await self.coord.execute(tool, args, IDEMPOTENT, epoch,
                                           lambda key, t=tool, a=args: self.executor.run(t, a, key))
            if rec.outcome == "never_ran":
                self.trace("memory_extract", ok=False, error="the user said something new: re-read next time")
                return
        self.mem_cursor = new[-1].id
        await self.send_memories()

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
        text = "\n".join("%s: %s" % ("User" if t.role == "user" else "Assistant", t.rendered(redact=True))
                         for t in turns)
        try:
            summary = await asyncio.wait_for(self.llm.complete(
                SUMMARY_SYSTEM, SUMMARY_PROMPT.format(previous=self.history.summary or "(none yet)", turns=text),
                faults=self.executor.faults, meter=self.meter), 45)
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
    """Every live conversation, by id, in memory. The actions they carried out are in the SQLite store."""

    def __init__(self, llm: LLM, store: Store, memory: MemoryStore, cfg: Config = CONFIG,
                 local: Optional[LocalLLM] = None) -> None:
        self.llm, self.store, self.memory, self.cfg = llm, store, memory, cfg
        self.local = local or LocalLLM(cfg.local_base_url, cfg.local_model, cfg.local_timeout_s)
        self.items: Dict[str, Session] = {}

    def get(self, sid: Optional[str], user: Optional[str] = None) -> Session:
        now = time.monotonic()
        for k, s in list(self.items.items()):
            if s.socket is None and s.reply is None and now - s.last_active > self.cfg.session_idle_s:
                del self.items[k]
        if sid and sid in self.items:
            return self.items[sid]
        s = Session(sid or uuid.uuid4().hex[:12], self.llm, self.store, self.memory,
                    user or "user-" + uuid.uuid4().hex[:8], self.cfg, local=self.local)
        self.items[s.id] = s
        return s
