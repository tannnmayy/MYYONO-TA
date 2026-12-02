"""Task 5: the prototype against the six situations the assignment names, N times each, on the real Gemini API.

    python -m eval.run_scenarios --runs 3

Starts its own server (fresh databases), drives it over the browser's WebSocket protocol, and checks what the server
really holds afterwards (history, reminders, the message outbox, memory), not only what the assistant said.
Writes results/run-<time>.json (every check, every timing) and results/summary-<time>.md (the tables for the report).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from conftest import Chat, _start, session_view  # noqa: E402

LONG = "Write a 400-word story about a lighthouse keeper and a storm. Plain prose, no title."


class Case:
    """One scenario run: named checks, and the timings it measured."""

    def __init__(self, situation: str, name: str) -> None:
        self.situation, self.name = situation, name
        self.checks: List[Dict[str, Any]] = []
        self.metrics: Dict[str, float] = {}
        self.notes: List[str] = []

    def check(self, what: str, ok: bool, detail: Any = "") -> None:
        self.checks.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})

    def ok(self) -> bool:
        return bool(self.checks) and all(c["ok"] for c in self.checks)


def outcomes(c: Chat, tool: str = None):
    final = {}
    for m in c.log:
        if m["type"] == "action" and m["outcome"] in ("done", "never_ran", "not_repeated", "unknown", "failed"):
            final[m["id"]] = m
    return [m for _, m in sorted(final.items()) if tool is None or m["tool"] == tool]


def times(view) -> List[str]:
    return sorted(r["time"] for r in view["reminders"])


def user_id() -> str:
    return "eval-" + uuid.uuid4().hex[:6]


async def after_update(c: Chat, start: int) -> None:
    await c.wait(lambda m: m["type"] == "memories", 60, since=start)


# =========================================================================================== 1
async def s1_stop(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    start = len(c.log)
    await c.send(type="message", text=LONG)
    first = await c.wait(lambda m: m["type"] == "delta", 60, since=start)
    await asyncio.sleep(0.3)
    await c.send(type="stop")
    end = await c.wait(lambda m: m["type"] == "turn_end" and m["turn"] == first["turn"], 30, since=start)
    await asyncio.sleep(1.5)
    at = next(i for i, m in enumerate(c.log) if m is end)
    turns = session_view(url, c.sid)["history"]["turns"]
    case.metrics["stop_ms"] = end.get("stop_ms", -1)
    case.check("the reply ends as 'stopped'", end["status"] == "stopped", end["status"])
    case.check("no piece of it arrives after it ended",
               not [m for m in c.log[at:] if m["type"] == "delta" and m["turn"] == first["turn"]])
    case.check("the history keeps exactly what was shown", turns[-1]["text"] == c.text_of(first["turn"]).rstrip())
    await c.close()


async def s1_new_message(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    start = len(c.log)
    await c.send(type="message", text=LONG)
    first = await c.wait(lambda m: m["type"] == "delta", 60, since=start)
    await asyncio.sleep(0.3)
    r = await c.ask("Stop, change of plan: make it a two-sentence story about a friendly dragon instead.")
    turns = session_view(url, c.sid)["history"]["turns"]
    cut = next(m for m in c.log if m["type"] == "turn_end" and m["turn"] == first["turn"])
    case.metrics["stop_ms"] = cut.get("stop_ms", -1)
    case.check("the old reply is cut off, keeping what was shown",
               cut["status"] == "cut_off" and turns[1]["text"] == c.text_of(first["turn"]).rstrip())
    case.check("the new reply follows the new instruction",
               "dragon" in r["text"].lower() and "lighthouse" not in r["text"].lower(), r["text"][:120])
    await c.close()


async def s1_voice(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    r = await c.ask("Describe the city of Jaipur in about 80 words.")
    await c.send(type="interrupt", turn=r["turn"], heard=40)
    heard = await c.wait(lambda m: m["type"] == "heard", 10)
    t = session_view(url, c.sid)["history"]["turns"][-1]
    case.check("talking over the voice keeps only what was heard",
               t["status"] == "cut_off" and t["text"] == r["text"][:40].rstrip() == heard["text"])
    await c.close()


# =========================================================================================== 2
async def s2_while_waiting(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
    await asyncio.sleep(0.3)
    await c.send(type="activity", on=True, source="typing")       # starts typing the correction at once
    await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "waiting", 60)
    await asyncio.sleep(0.5)
    await c.ask("Actually, make that 7 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    case.check("exactly one reminder, at 19:00", times(view) == ["19:00"], view["reminders"])
    case.check("the 18:00 plan never ran", any(m["outcome"] == "never_ran" and m["args"].get("time") == "18:00"
                                              for m in outcomes(c)), [(m["args"], m["outcome"]) for m in outcomes(c)])
    case.check("18:00 never reached the store", all("18:00" not in str(a["args"]) for a in view["stored_actions"]))
    await c.close()


async def s2_after_it_ran(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
    await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "done", 60)
    await c.ask("Actually, make that 7 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    case.check("changed, not doubled: one reminder at 19:00", times(view) == ["19:00"], view["reminders"])
    await c.close()


async def s2_before_any_plan(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
    await asyncio.sleep(0.25)
    await c.ask("Actually, make that 7 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    case.check("the two messages were read as one request", any(m["type"] == "user" and m["joined"] for m in c.log))
    case.check("exactly one reminder, at 19:00", times(view) == ["19:00"], view["reminders"])
    await c.close()


# =========================================================================================== 3
async def s3_parallel(url, case: Case):
    async def one(i):
        c = await Chat(url).connect(user=user_id())
        r = await c.ask("Remind me to take break number %d at %02d:30." % (i, 18 + i))
        await asyncio.sleep(0.3)
        await c.close()
        return c.sid, "%02d:30" % (18 + i), r
    t0 = time.monotonic()
    results = await asyncio.gather(*[one(i) for i in range(5)])
    case.metrics["parallel_total_s"] = round(time.monotonic() - t0, 2)
    for sid, at, r in results:
        case.check("conversation for %s holds exactly its own reminder" % at, times(session_view(url, sid)) == [at],
                   session_view(url, sid)["reminders"])


async def s3_double_send(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="message", text="Remind me to pay rent at 10 AM.")
    await asyncio.sleep(0.05)
    await c.send(type="message", text="Remind me to pay rent at 10 AM.")
    await c.wait(lambda m: m["type"] == "turn_end" and m.get("status") == "complete", 60)
    await asyncio.sleep(0.5)
    case.check("a double send makes one reminder", times(session_view(url, c.sid)) == ["10:00"])
    await c.close()


async def s3_two_requests_at_once(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="message", text="Remind me to buy milk at 8 PM.")
    await asyncio.sleep(0.1)
    await c.send(type="message", text="And remind me to call mom at 9 PM.")
    await c.wait(lambda m: m["type"] == "turn_end" and m.get("status") == "complete", 60)
    await asyncio.sleep(0.5)
    case.check("both requests are carried out, once each", times(session_view(url, c.sid)) == ["20:00", "21:00"],
               session_view(url, c.sid)["reminders"])
    await c.close()


# =========================================================================================== 4
async def s4_model_offline(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", offline=True)
    start = len(c.log)
    t0 = time.monotonic()
    await c.send(type="message", text="What is the capital of Japan? One word.")
    err = await c.wait(lambda m: m["type"] == "error", 30, since=start)
    case.metrics["told_offline_s"] = round(time.monotonic() - t0, 2)
    case.check("the user is told at once, with a Retry", err.get("retry") is True, err.get("text"))
    turns = session_view(url, c.sid)["history"]["turns"]
    case.check("the request is kept open (nothing invented)", turns[-1]["role"] == "user")
    await c.send(type="drill", offline=False)                      # the network is back
    start = len(c.log)
    await c.send(type="retry")
    end = await c.wait(lambda m: m["type"] == "turn_end" and m.get("status") == "complete", 60, since=start)
    text = c.text_of(end["turn"])
    case.check("Retry answers the same question once the network is back", "tokyo" in text.lower(), text)
    users = [t for t in session_view(url, c.sid)["history"]["turns"] if t["role"] == "user"]
    case.check("the question is not duplicated", len(users) == 1)
    await c.close()


async def s4_stream_dropped(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", drop_stream_after=2)
    start = len(c.log)
    await c.send(type="message", text=LONG)
    end = await c.wait(lambda m: m["type"] == "turn_end", 60, since=start)
    err = await c.wait(lambda m: m["type"] == "error", 10, since=start)
    turns = session_view(url, c.sid)["history"]["turns"]
    case.check("the reply ends as 'connection dropped'", end["status"] == "failed", end["status"])
    case.check("what arrived is kept, marked", turns[-1]["status"] == "failed" and turns[-1]["text"])
    case.check("the user is told", "dropped" in err.get("text", "").lower(), err.get("text"))
    await c.close()


async def s4_action_reply_lost(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", lose_reply=1)
    await c.ask("Remind me to buy milk at 8 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    done = [m for m in outcomes(c, "set_reminder") if m["outcome"] == "done"]
    case.check("retried with the same key: done on attempt 2", done and done[0].get("attempts") == 2,
               [(m["outcome"], m.get("attempts")) for m in outcomes(c)])
    case.check("exactly one reminder, one stored action", times(view) == ["20:00"] and len(view["stored_actions"]) == 1)
    await c.close()


async def s4_message_reply_lost(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", lose_reply=1)
    r = await c.ask("Text Rahul that I'm running 10 minutes late.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    sends = outcomes(c, "send_message")
    case.check("outcome 'unknown', one attempt, never resent",
               sends and sends[0]["outcome"] == "unknown" and sends[0].get("attempts") == 1, sends[:1])
    case.check("the message went out exactly once", len(view["outbox"]) == 1, view["outbox"])
    said = r["text"].lower()
    case.check("the user is told it may not have gone through",
               any(w in said for w in ("may not", "may or may not", "not sure", "couldn't confirm", "check")), r["text"])
    await c.close()


async def s4_browser_dropped(url, case: Case):
    user = user_id()
    c = await Chat(url).connect(user=user)
    start = len(c.log)
    await c.send(type="message", text=LONG)
    first = await c.wait(lambda m: m["type"] == "delta", 60, since=start)
    await asyncio.sleep(0.3)
    await c.ws.close()                                              # the browser's connection drops
    await asyncio.sleep(1.0)
    c2 = await Chat(url).connect(sid=c.sid, user=user)              # it reconnects
    turns = c2.welcome["history"]["turns"]
    case.check("reconnecting gives the same conversation back", c2.sid == c.sid and turns and turns[0]["role"] == "user")
    case.check("the reply nobody finished seeing is marked, not completed in the dark",
               turns[-1]["role"] == "assistant" and turns[-1]["status"] == "failed", [t["status"] for t in turns])
    r = await c2.ask("In one sentence: what was the story about?")
    case.check("the conversation carries on", "lighthouse" in r["text"].lower(), r["text"][:120])
    await c2.close()


async def s4_embeddings_offline(url, case: Case):
    user = user_id()
    a = await Chat(url).connect(user=user)
    s = len(a.log)
    await a.ask("I live in Pune.")
    await after_update(a, s)
    await a.close()
    b = await Chat(url).connect(user=user)
    await b.send(type="drill", offline=True)
    await b.wait(lambda m: m["type"] == "drills", 10)
    s = len(b.log)
    await b.send(type="message", text="Which city do I live in?")
    used = await b.wait(lambda m: m["type"] == "memory_used", 30, since=s)
    case.check("memory retrieval falls back instead of failing", used["mode"].startswith("fallback"), used["mode"])
    case.check("the fallback still has the core facts", any("pune" in x["value"].lower() for x in used["items"]))
    await b.close()


# =========================================================================================== 5
async def s5_model_repeats(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", repeat_calls=True)
    await c.ask("Remind me to water the plants at 7 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    sets = outcomes(c, "set_reminder")
    case.check("the repeated call is answered 'not repeated'", [m["outcome"] for m in sets][:2] == ["done", "not_repeated"],
               [m["outcome"] for m in sets])
    case.check("exactly one reminder", times(view) == ["19:00"], view["reminders"])
    await c.close()


async def s5_asked_again_later(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.ask("Remind me to call the bank at 11 AM.")
    r = await c.ask("Remind me to call the bank at 11 AM.")
    await asyncio.sleep(0.5)
    case.check("asked again in a later request: still one reminder", times(session_view(url, c.sid)) == ["11:00"])
    await c.close()


async def s5_lost_reply_retry(url, case: Case):
    c = await Chat(url).connect(user=user_id())
    await c.send(type="drill", lose_reply=1)
    await c.ask("Remind me to stretch at 6 PM.")
    await asyncio.sleep(0.5)
    view = session_view(url, c.sid)
    case.check("a retry after a lost reply does not do it twice",
               times(view) == ["18:00"] and len(view["stored_actions"]) == 1, view["reminders"])
    await c.close()


# =========================================================================================== 6
async def s6_corrected_fact(url, case: Case):
    user = user_id()
    a = await Chat(url).connect(user=user)
    s = len(a.log)
    await a.ask("My sister Priya's birthday is on 12 March.")
    await after_update(a, s)
    s = len(a.log)
    await a.ask("Sorry, I got that wrong. Her birthday is on 21 March.")
    await after_update(a, s)
    await a.close()
    b = await Chat(url).connect(user=user)
    r = await b.ask("When is my sister's birthday? Answer with the date only.")
    view = session_view(url, b.sid)
    live = [m for m in view["memories"] if "march" in m["value"].lower()]
    case.check("one live value, the corrected one", len(live) == 1 and "21" in live[0]["value"], view["memories"])
    used = next(m for m in b.log if m["type"] == "memory_used")
    case.check("the outdated value is never retrieved", not any("12" in x["value"] for x in used["items"]))
    case.check("the answer uses the corrected value", "21" in r["text"] and "12" not in r["text"], r["text"])
    await b.close()


async def s6_expired_fact(url, case: Case):
    user = user_id()
    a = await Chat(url).connect(user=user)
    s = len(a.log)
    await a.ask("I live in Pune. This weekend I'm in Delhi for a friend's wedding.")
    await after_update(a, s)
    await a.close()
    b = await Chat(url).connect(user=user)
    await b.send(type="drill", clock_offset_days=7)
    await b.wait(lambda m: m["type"] == "memories", 10)
    r = await b.ask("Which city am I in right now? Answer with one word.")
    used = next(m for m in b.log if m["type"] == "memory_used")
    case.check("the expired fact is not retrieved", not any("delhi" in x["value"].lower() for x in used["items"]))
    case.check("the answer falls back to the lasting fact", "pune" in r["text"].lower(), r["text"])
    await b.close()


async def s6_contradiction(url, case: Case):
    a = await Chat(url).connect(user=user_id())
    s = len(a.log)
    await a.ask("I'm vegetarian.")
    await after_update(a, s)
    s = len(a.log)
    await a.ask("I had a chicken burger for lunch yesterday, it was great.")
    await after_update(a, s)
    nxt = await a.ask("What should I cook tonight? One line.")
    view = session_view(url, a.sid)
    diet = [m for m in view["memories"] if m["key"] == "diet"]
    case.check("the stored fact is not silently overwritten", diet and "vegetarian" in diet[0]["value"].lower(), diet)
    case.check("the contradiction is flagged to ask the user", any(m["type"] == "memory_confirm" for m in a.log[s:]))
    case.notes.append("next reply: " + nxt["text"].strip()[:200])
    await a.close()


async def s6_mid_sentence(url, case: Case):
    a = await Chat(url).connect(user=user_id())
    s = len(a.log)
    await a.ask("My manager's name is Arjun, no wait, sorry, it's Karan.")
    await after_update(a, s)
    view = session_view(url, a.sid)
    case.check("only the final value is stored", any("karan" in m["value"].lower() for m in view["memories"]))
    case.check("the abandoned value was never written", not any("arjun" in m["value"].lower() for m in view["memory_log"]))
    await a.close()


async def s6_habit_learned(url, case: Case):
    """Shown, never stated: Python questions in three separate conversations. Short-term until the third."""
    user = user_id()
    qs = ["How do I reverse a list in Python? One line.", "What does a Python dictionary comprehension look like? One line.",
          "How do I read a CSV file in Python? One line."]
    long_term = []
    for q in qs:
        c = await Chat(url).connect(user=user)
        s = len(c.log)
        await c.ask(q)
        await after_update(c, s)
        view = session_view(url, c.sid)
        long_term.append([m for m in view["memories"] if str(m.get("source") or "").startswith("noticed in")])
        await c.close()
    case.check("after one conversation it is only noticed (short-term)", not long_term[0], long_term[0])
    case.check("after three separate conversations it is long-term", bool(long_term[2]), long_term[2])


SITUATIONS: List[tuple] = [
    ("1. The user interrupts an ongoing AI response", [
        ("Stop pressed mid-answer", s1_stop), ("A new message mid-answer", s1_new_message),
        ("Talking over the voice", s1_voice)]),
    ("2. The user changes an instruction during execution", [
        ("6 PM -> 7 PM while the action waits", s2_while_waiting), ("6 PM -> 7 PM after it ran", s2_after_it_ran),
        ("6 PM -> 7 PM before any plan", s2_before_any_plan)]),
    ("3. Multiple requests arrive simultaneously", [
        ("5 conversations at once", s3_parallel), ("A double send", s3_double_send),
        ("Two requests 0.1 s apart", s3_two_requests_at_once)]),
    ("4. Network connectivity is lost during a request", [
        ("Model unreachable, then back", s4_model_offline), ("Answer stream drops part-way", s4_stream_dropped),
        ("Reminder done, reply lost", s4_action_reply_lost), ("Message sent, reply lost", s4_message_reply_lost),
        ("Browser connection drops mid-answer", s4_browser_dropped),
        ("Embeddings unreachable", s4_embeddings_offline)]),
    ("5. The AI attempts the same action more than once", [
        ("The model asks twice", s5_model_repeats), ("The same request later", s5_asked_again_later),
        ("A retry after a lost reply", s5_lost_reply_retry)]),
    ("6. Memory retrieves outdated or conflicting information", [
        ("A corrected fact", s6_corrected_fact), ("An expired temporary fact", s6_expired_fact),
        ("A contradiction", s6_contradiction), ("A correction inside one sentence", s6_mid_sentence),
        ("A habit learned only from repeated evidence", s6_habit_learned)]),
]


async def run_all(url: str, runs: int, only: str = "") -> List[Case]:
    cases: List[Case] = []
    for situation, items in SITUATIONS:
        for name, fn in items:
            if only and only.lower() not in (situation + name).lower():
                continue
            for n in range(runs):
                case = Case(situation, name)
                t0 = time.monotonic()
                try:
                    await asyncio.wait_for(fn(url, case), 180)
                except Exception as exc:
                    case.check("ran to the end", False, "%s: %s" % (type(exc).__name__, str(exc)[:240]))
                    case.notes.append(traceback.format_exc()[-600:])
                case.metrics["seconds"] = round(time.monotonic() - t0, 1)
                cases.append(case)
                print("%-4s %-55s %-38s run %d  %s" % ("PASS" if case.ok() else "FAIL", situation[:55], name[:38],
                                                       n + 1, "" if case.ok() else
                                                       [c["check"] for c in case.checks if not c["ok"]]), flush=True)
    return cases


def summarise(cases: List[Case], runs: int) -> str:
    lines = ["| Situation | Case | Passed | Failed checks |", "|---|---|---|---|"]
    seen = []
    for c in cases:
        if (c.situation, c.name) in seen:
            continue
        seen.append((c.situation, c.name))
        group = [x for x in cases if (x.situation, x.name) == (c.situation, c.name)]
        failed = sorted({ch["check"] for x in group for ch in x.checks if not ch["ok"]})
        lines.append("| %s | %s | %d / %d | %s |" % (c.situation, c.name, sum(x.ok() for x in group), len(group),
                                                  "; ".join(failed) or ""))
    total = sum(c.ok() for c in cases)
    checks = [ch for c in cases for ch in c.checks]
    stops = [c.metrics["stop_ms"] for c in cases if c.metrics.get("stop_ms", -1) >= 0]
    lines += ["", "**%d of %d case runs passed; %d of %d individual checks passed.**" % (
        total, len(cases), sum(ch["ok"] for ch in checks), len(checks))]
    if stops:
        lines.append("Interrupt to reply ended: median %.1f ms, worst %.1f ms (%d interruptions)." % (
            statistics.median(stops), max(stops), len(stops)))
    off = [c.metrics["told_offline_s"] for c in cases if "told_offline_s" in c.metrics]
    if off:
        lines.append("Network off to the user being told: median %.2f s." % statistics.median(off))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="", help="run only cases whose situation or name contains this")
    args = ap.parse_args()
    proc, url = _start({})
    try:
        started = time.strftime("%Y%m%d-%H%M%S")
        cases = asyncio.run(run_all(url, args.runs, args.only))
    finally:
        proc.kill()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / ("run-%s.json" % started)).write_text(json.dumps(
        [{"situation": c.situation, "case": c.name, "ok": c.ok(), "checks": c.checks, "metrics": c.metrics,
          "notes": c.notes} for c in cases], indent=1), encoding="utf-8")
    summary = summarise(cases, args.runs)
    (out / ("summary-%s.md" % started)).write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    return 0 if all(c.ok() for c in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
