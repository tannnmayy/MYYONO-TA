"""The coordinator: whether and when an action may run, and that it runs at most once.

Ported from DUET's coordinator (duet_voice/coordinator.py), adapted from a voice pipeline to a chat with typing and
browser speech. The model only *proposes* an action; every action passes here:

    plan ──► gate ──────────────────────────► ledger ──► run ─────────────► record
             epoch still current?             already      retry only if     done · not repeated ·
             user quiet for the hold?         done here?   it cannot double  unknown · failed · never ran
             not typing / speaking?

* Epochs. Every message, Stop or barge-in advances the epoch. A plan made in an older epoch is outdated: it is
  never run ("never ran"). The last epoch check and the start of the action happen with no `await` between them,
  so in asyncio's single thread nothing can slip in between.
* The commit hold. A state-changing action waits until the user has been quiet for a short hold after their last
  message (longer after "actually", "no wait", or words that trail off), and while they are typing or speaking.
  A quick "actually, 7 PM" therefore lands *before* the 6 PM action, which then never runs. The hold overlaps the
  model's own thinking time, so it rarely adds delay. Reads skip it.
* Only messages void a plan. Typing or speech that brings no message (deleted text, a cough) only makes the action
  wait, up to `activity_timeout_s` after the last sign of it.
* The ledger. An identical action already done in this request is answered from the ledger ("not repeated").
* The retry policy, by action class:
      read        retried once
      idempotent  retried once *with the same idempotency key*: the store refuses a key it has seen, so a retry
                  after a lost reply cannot do it twice
      once        never retried: without idempotency there is no way to know whether a lost reply means "not done"
                  or "done"; the outcome is "unknown" and the user is told, never a blind second attempt
* One writer per conversation. Actions in one conversation run one at a time (a lock), and an action that has
  started is shielded: an interruption cannot cut it in half, it finishes and is recorded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

READ, IDEMPOTENT, ONCE = "read", "idempotent", "once"


class Superseded(Exception):
    """The user said something new after this action was planned."""


class Transient(Exception):
    """A failure before the action could have happened (the service refused or was down)."""


def canonical(tool: str, args: Dict[str, Any]) -> str:
    """The action as a key: the tool plus its arguments, case-, order- and spacing-insensitive, nulls dropped."""
    def norm(v: Any) -> Any:
        if isinstance(v, str):
            return " ".join(v.lower().split())
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: norm(x) for k, x in sorted(v.items())}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v
    clean = {k: norm(v) for k, v in sorted(args.items()) if v is not None}
    return tool + ":" + json.dumps(clean, sort_keys=True, default=str)


# Words that say the user is revising, or has not finished (generic English, from DUET)
_REVISING = re.compile(r"\b(no,? wait|wait,? no|actually|i mean|scratch that|changed? my mind|on second thought|"
                       r"instead|make (?:it|that)|rather|correction|sorry,? i meant)", re.I)
_DANGLING = re.compile(r"(\b(and|or|but|so|then|also|because|with|to|for|of|the|a|an|um+|uh+|er+|like|"
                       r"let me (?:think|see|check))|,|\.\.\.|-)\s*$", re.I)


@dataclass
class Record:
    id: int
    tool: str
    args: Dict[str, Any]
    kind: str                     # read | idempotent | once
    epoch: int                    # the epoch the plan was made in
    request: int                  # the request (open user turn) it belongs to
    outcome: str = "planned"      # planned | waiting | running | done | not_repeated | unknown | failed | never_ran
    key: str = ""                 # the idempotency key sent to the store
    attempts: int = 0
    result: Any = None
    error: str = ""
    planned_at: float = field(default_factory=time.monotonic)
    finished_at: float = 0.0
    task: Optional[asyncio.Future] = None
    settled: Optional[asyncio.Future] = None   # resolved with the final outcome

    def export(self) -> Dict[str, Any]:
        return {"id": self.id, "tool": self.tool, "args": self.args, "kind": self.kind, "epoch": self.epoch,
                "request": self.request, "outcome": self.outcome, "attempts": self.attempts,
                "result": self.result, "error": self.error}


class Coordinator:
    def __init__(self, session: str, hold_s: float = 1.2, revising_hold_s: float = 2.0, dangling_hold_s: float = 2.5,
                 activity_timeout_s: float = 4.0, activity_max_s: float = 20.0, action_timeout_s: float = 6.0,
                 emit: Callable[[Dict[str, Any]], None] = lambda ev: None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.session = session
        self.hold_s, self.revising_hold_s, self.dangling_hold_s = hold_s, revising_hold_s, dangling_hold_s
        self.activity_timeout_s, self.activity_max_s = activity_timeout_s, activity_max_s
        self.action_timeout_s = action_timeout_s
        self.emit = emit
        self.clock = clock
        self.epoch = 0
        self.request = 0
        self.open_text = ""                  # what the user has said in the open request
        self.last_input = clock()            # when their last message arrived
        self.active_since: Optional[float] = None   # typing or speaking, since
        self.active_ping = 0.0                       # the last sign of it
        self.ledger: Dict[str, Record] = {}  # canonical action -> its record, for this request
        self.records: List[Record] = []      # every action, in order
        self.lock = asyncio.Lock()           # one action at a time in this conversation
        self._ids = 0

    # -- what the user does ------------------------------------------------------------------------
    def bump(self) -> int:
        """A new message, Stop or barge-in: every plan made before now is outdated."""
        self.epoch += 1
        return self.epoch

    def heard(self, open_text: str, request: int) -> None:
        """A message arrived (after bump()): the open request's words, and which request it is."""
        self.last_input = self.clock()
        self.active_since = None
        self.open_text = open_text
        if request != self.request:          # a new request: "already done" starts afresh
            self.request = request
            self.ledger = {}

    def activity(self, on: bool) -> None:
        """The user is typing or speaking (on), or stopped (off). It pauses actions; it never voids a plan."""
        now = self.clock()
        if on:
            if self.active_since is None or now - self.active_ping > self.activity_timeout_s:
                self.active_since = now
            self.active_ping = now
        else:
            self.active_since = None

    def active(self) -> bool:
        if self.active_since is None:
            return False
        now = self.clock()
        if now - self.active_ping > self.activity_timeout_s or now - self.active_since > self.activity_max_s:
            self.active_since = None         # they stopped without saying so, or it went on far too long
            return False
        return True

    def hold(self) -> float:
        text = self.open_text or ""
        if _DANGLING.search(text):
            return self.dangling_hold_s
        if _REVISING.search(text):
            return self.revising_hold_s
        return self.hold_s

    # -- the gate ------------------------------------------------------------------------------------
    async def gate(self, epoch: int, rec: Record) -> None:
        """Return when the action may start; raise Superseded if the user said something new since the plan."""
        told = ""
        while True:
            if epoch != self.epoch:
                raise Superseded()
            if self.active():
                if told != "active":
                    told = "active"
                    self._event(rec, "waiting", why="you are typing or speaking")
                await asyncio.sleep(0.05)
                continue
            quiet, hold = self.clock() - self.last_input, self.hold()
            if quiet >= hold:
                return
            if told != "hold":
                told = "hold"
                self._event(rec, "waiting", why="hold: %.1f s of quiet after your last message" % hold,
                            hold_s=round(hold, 1), left_s=round(hold - quiet, 1))
            await asyncio.sleep(min(0.05, hold - quiet))

    # -- one action -----------------------------------------------------------------------------------
    async def execute(self, tool: str, args: Dict[str, Any], kind: str, epoch: int,
                      run: Callable[[str], Awaitable[Any]]) -> Record:
        """Gate, ledger, run with the retry policy, record. `run(key)` carries out the action with that
        idempotency key. Returns the record; its outcome says what happened."""
        self._ids += 1
        rec = Record(self._ids, tool, dict(args), kind, epoch, self.request)
        rec.settled = asyncio.get_running_loop().create_future()
        self.records.append(rec)
        action = canonical(tool, args)
        while True:
            previous = self.ledger.get(action)
            if previous is None or previous.outcome in ("failed", "never_ran"):
                break
            if not previous.settled.done():
                # The same action is already planned or running in this request (the model asked twice, or two
                # copies arrived at once): wait for that one instead of racing it through the gate.
                await asyncio.shield(previous.settled)
                continue
            rec.result, rec.error = previous.result, previous.error
            rec.outcome = "not_repeated" if previous.outcome == "done" else "unknown"
            self._event(rec, rec.outcome, why="the same action already %s in this request" %
                        ("ran" if previous.outcome == "done" else "was tried, outcome unknown"))
            rec.settled.set_result(rec.outcome)
            return rec
        self.ledger[action] = rec              # reserved now, at planning time, not after the gate
        self._event(rec, "planned")
        try:
            if kind == READ:
                if epoch != self.epoch:
                    raise Superseded()
            else:
                await self.gate(epoch, rec)
        except (Superseded, asyncio.CancelledError) as exc:
            rec.outcome = "never_ran"
            if self.ledger.get(action) is rec:
                del self.ledger[action]
            rec.settled.set_result(rec.outcome)
            self._event(rec, "never_ran", why="you said something new before it ran")
            if isinstance(exc, asyncio.CancelledError):
                raise
            return rec
        # Committed. No await since the gate's last epoch check: nothing can have changed in between.
        rec.key = hashlib.sha256(("%s|%d|%s" % (self.session, self.request, action)).encode()).hexdigest()[:24]
        rec.outcome = "running"
        rec.task = asyncio.ensure_future(self._run(rec, run))
        return await asyncio.shield(rec.task)   # an interruption cannot cut a started action in half

    async def _run(self, rec: Record, run: Callable[[str], Awaitable[Any]]) -> Record:
        async with self.lock:
            attempts = 1 if rec.kind == ONCE else 2
            for attempt in range(attempts):
                rec.attempts += 1
                try:
                    result = await asyncio.wait_for(run(rec.key), self.action_timeout_s)
                    if isinstance(result, dict) and result.get("status") == "error":
                        rec.result, rec.outcome, rec.error = result, "failed", str(result.get("error", ""))
                        break                     # the service said no (bad input): retrying changes nothing
                    rec.result, rec.outcome, rec.error = result, "done", ""
                    break
                except asyncio.TimeoutError:
                    # No reply in time. The action may have happened: only an idempotent retry is safe.
                    rec.outcome, rec.error = "unknown", "no reply within %.0f s" % self.action_timeout_s
                except Transient as exc:
                    rec.outcome, rec.error = "failed", str(exc)
                except Exception as exc:          # a bug or an unexpected error: not retried
                    rec.outcome, rec.error = "failed", "%s: %s" % (type(exc).__name__, exc)
                    break
                if attempt + 1 < attempts:
                    self._event(rec, "retrying", why="%s; retrying with the same key (safe: it cannot run twice)"
                                % rec.error)
                    await asyncio.sleep(0.3)
        rec.finished_at = time.monotonic()
        action = canonical(rec.tool, rec.args)
        if rec.outcome == "failed" and self.ledger.get(action) is rec:
            del self.ledger[action]               # it did not happen: it may be tried again
        if not rec.settled.done():
            rec.settled.set_result(rec.outcome)
        why = {"unknown": "no reply: it may or may not have happened, so it is not sent again",
               "failed": rec.error}.get(rec.outcome, "")
        self._event(rec, rec.outcome, why=why, attempts=rec.attempts,
                    deduplicated=bool(isinstance(rec.result, dict) and rec.result.get("deduplicated")))
        return rec

    def _event(self, rec: Record, outcome: str, **extra: Any) -> None:
        try:
            self.emit({"type": "action", "id": rec.id, "tool": rec.tool, "args": rec.args, "retry_class": rec.kind,
                       "epoch": rec.epoch, "outcome": outcome, **extra})
        except Exception:   # the timeline is a view; it never breaks an action (but say so)
            import logging
            logging.getLogger("task2.coordinator").exception("could not report action %d (%s)", rec.id, outcome)
