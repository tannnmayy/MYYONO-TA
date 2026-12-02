"""The coordinator and the store, checked directly: the gate, epochs, typing/speaking, the ledger, the retry
policy, shielding, one writer, and idempotency keys under concurrency. No model is involved: these are the rules."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from app.coordinator import IDEMPOTENT, ONCE, READ, Coordinator, Transient
from app.store import Store


def run(coro):
    return asyncio.run(coro)


def make(**kw) -> Coordinator:
    c = Coordinator("s1", hold_s=0.2, revising_hold_s=0.4, dangling_hold_s=0.5, activity_timeout_s=0.6,
                    action_timeout_s=0.5, **kw)
    c.bump()
    c.heard("Remind me to call Rahul at 6 PM.", request=1)
    return c


def counter():
    calls = []

    async def act(key):
        calls.append(key)
        return {"status": "ok", "note": "done"}
    return calls, act


def test_an_action_waits_for_the_hold_then_runs():
    async def go():
        c = make()
        calls, act = counter()
        t0 = time.monotonic()
        rec = await c.execute("set_reminder", {"text": "Call Rahul", "time": "18:00"}, IDEMPOTENT, c.epoch, act)
        return rec, calls, time.monotonic() - t0
    rec, calls, took = run(go())
    assert rec.outcome == "done" and len(calls) == 1
    assert took >= 0.18, "it waited for the hold"


def test_a_new_message_during_the_hold_means_it_never_runs():
    async def go():
        c = make()
        calls, act = counter()
        task = asyncio.ensure_future(c.execute("set_reminder", {"text": "Call Rahul", "time": "18:00"},
                                               IDEMPOTENT, c.epoch, act))
        await asyncio.sleep(0.05)
        c.bump()                                     # "Actually, make that 7 PM."
        return await task, calls
    rec, calls = run(go())
    assert rec.outcome == "never_ran" and calls == []


def test_a_revision_gets_a_longer_hold():
    c = make()
    assert c.hold() == 0.2
    c.heard("Remind me at 6. Actually, make that 7", request=1)
    assert c.hold() == 0.4
    c.heard("Remind me at 6 and", request=1)
    assert c.hold() == 0.5


def test_typing_or_speaking_pauses_an_action_without_voiding_it():
    async def go():
        c = make()
        calls, act = counter()
        task = asyncio.ensure_future(c.execute("set_reminder", {"text": "Call Rahul", "time": "18:00"},
                                               IDEMPOTENT, c.epoch, act))
        for _ in range(8):                           # typing for 0.8 s, well past the 0.2 s hold
            c.activity(True)
            await asyncio.sleep(0.1)
        paused = not task.done()
        c.activity(False)                            # they stopped (and sent nothing)
        return paused, await task, calls
    paused, rec, calls = run(go())
    assert paused, "the action waited while they typed"
    assert rec.outcome == "done" and len(calls) == 1, "typing alone never voids a plan"


def test_typing_that_stops_without_a_word_lets_the_action_go_ahead():
    async def go():
        c = make()
        calls, act = counter()
        c.activity(True)                              # a key press, then nothing (no "off" either)
        rec = await c.execute("set_reminder", {"text": "Call Rahul", "time": "18:00"}, IDEMPOTENT, c.epoch, act)
        return rec, calls
    rec, calls = run(go())
    assert rec.outcome == "done" and len(calls) == 1


def test_the_same_action_twice_in_one_request_runs_once():
    async def go():
        c = make()
        calls, act = counter()
        a = await c.execute("set_reminder", {"text": "Call Rahul", "time": "19:00"}, IDEMPOTENT, c.epoch, act)
        b = await c.execute("set_reminder", {"time": "19:00", "text": "call  rahul"}, IDEMPOTENT, c.epoch, act)
        return a, b, calls
    a, b, calls = run(go())
    assert (a.outcome, b.outcome, len(calls)) == ("done", "not_repeated", 1)


def test_two_identical_actions_at_the_same_moment_run_once():
    async def go():
        c = make()
        calls, act = counter()
        args = {"text": "Call Rahul", "time": "19:00"}
        a, b = await asyncio.gather(c.execute("set_reminder", args, IDEMPOTENT, c.epoch, act),
                                    c.execute("set_reminder", dict(args), IDEMPOTENT, c.epoch, act))
        return sorted([a.outcome, b.outcome]), calls
    outcomes, calls = run(go())
    assert outcomes == ["done", "not_repeated"] and len(calls) == 1


def test_a_lost_reply_on_an_idempotent_action_is_retried_with_the_same_key():
    async def go():
        c = make()
        keys = []

        async def act(key):
            keys.append(key)
            if len(keys) == 1:
                await asyncio.sleep(10)              # it happened, the reply never came
            return {"status": "ok", "deduplicated": True}
        rec = await c.execute("set_reminder", {"text": "Buy milk", "time": "20:00"}, IDEMPOTENT, c.epoch, act)
        return rec, keys
    rec, keys = run(go())
    assert rec.outcome == "done" and rec.attempts == 2
    assert len(keys) == 2 and keys[0] == keys[1], "the retry carries the same idempotency key"


def test_a_lost_reply_on_a_non_idempotent_action_is_never_retried():
    async def go():
        c = make()
        calls = []

        async def send(key):
            calls.append(key)
            await asyncio.sleep(10)                  # the message went out; the reply was lost
        rec = await c.execute("send_message", {"to": "Rahul", "text": "Running late"}, ONCE, c.epoch, send)
        again = await c.execute("send_message", {"to": "Rahul", "text": "Running late"}, ONCE, c.epoch, send)
        return rec, again, calls
    rec, again, calls = run(go())
    assert rec.outcome == "unknown" and rec.attempts == 1
    assert again.outcome == "unknown", "asking again in the same request does not resend it"
    assert len(calls) == 1


def test_a_refused_call_is_retried_only_when_safe():
    async def go():
        c = make()
        tries = {"idem": 0, "once": 0}

        def flaky(kind):
            async def act(key):
                tries[kind] += 1
                if tries[kind] == 1:
                    raise Transient("service down")
                return {"status": "ok"}
            return act
        a = await c.execute("set_reminder", {"text": "A", "time": "08:00"}, IDEMPOTENT, c.epoch, flaky("idem"))
        b = await c.execute("send_message", {"to": "X", "text": "hi"}, ONCE, c.epoch, flaky("once"))
        return a, b, tries
    a, b, tries = run(go())
    assert a.outcome == "done" and tries["idem"] == 2
    assert b.outcome == "failed" and tries["once"] == 1
    assert b.outcome == "failed"


def test_a_rejected_input_is_not_retried():
    async def go():
        c = make()
        calls = []

        async def act(key):
            calls.append(key)
            return {"status": "error", "error": "a reminder needs a 24-hour time"}
        return await c.execute("set_reminder", {"text": "A", "time": "7pm"}, IDEMPOTENT, c.epoch, act), calls
    rec, calls = run(go())
    assert rec.outcome == "failed" and len(calls) == 1


def test_a_started_action_finishes_even_if_the_reply_is_interrupted():
    async def go():
        c = make()
        done = []

        async def act(key):
            await asyncio.sleep(0.2)
            done.append(key)
            return {"status": "ok"}
        task = asyncio.ensure_future(c.execute("set_reminder", {"text": "A", "time": "08:00"}, IDEMPOTENT,
                                               c.epoch, act))
        while not c.records or c.records[-1].outcome != "running":
            await asyncio.sleep(0.01)
        task.cancel()                                # the user barges in while it is running
        await asyncio.sleep(0.4)
        return c.records[-1], done
    rec, done = run(go())
    assert len(done) == 1 and rec.outcome == "done", "it was not cut in half, and it was recorded"


def test_reads_skip_the_hold_but_not_the_epoch():
    async def go():
        c = make()
        calls, act = counter()
        t0 = time.monotonic()
        rec = await c.execute("list_reminders", {}, READ, c.epoch, act)
        old = await c.execute("list_reminders", {"x": 1}, READ, c.epoch - 1, act)
        return rec, old, time.monotonic() - t0
    rec, old, took = run(go())
    assert rec.outcome == "done" and took < 0.15
    assert old.outcome == "never_ran"


def test_actions_in_one_conversation_never_overlap():
    async def go():
        c = make()
        running, overlap = [0], [False]

        def act_for(n):
            async def act(key):
                running[0] += 1
                overlap[0] = overlap[0] or running[0] > 1
                await asyncio.sleep(0.05)
                running[0] -= 1
                return {"status": "ok"}
            return act
        await asyncio.gather(*[c.execute("set_reminder", {"text": "R%d" % i, "time": "08:00"}, IDEMPOTENT,
                                         c.epoch, act_for(i)) for i in range(6)])
        return overlap[0]
    assert run(go()) is False


# -- the store ------------------------------------------------------------------------------------
def test_the_store_does_an_action_once_per_key(tmp_path):
    s = Store(tmp_path / "a.db")
    a = s.apply("k1", "s1", "set_reminder", {"text": "Call Rahul", "time": "19:00"})
    b = s.apply("k1", "s1", "set_reminder", {"text": "Call Rahul", "time": "19:00"})
    assert a["status"] == "ok" and b.get("deduplicated") is True
    assert len(s.reminders("s1")) == 1 and len(s.actions("s1")) == 1


def test_twenty_threads_with_the_same_key_make_one_reminder(tmp_path):
    s = Store(tmp_path / "b.db")
    results = []

    def worker():
        results.append(s.apply("same-key", "s1", "set_reminder", {"text": "Water plants", "time": "08:00"}))
    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(s.reminders("s1")) == 1
    assert sum(1 for r in results if not r.get("deduplicated")) == 1


def test_asking_for_an_existing_reminder_again_does_not_make_a_second(tmp_path):
    s = Store(tmp_path / "c.db")
    s.apply("req1", "s1", "set_reminder", {"text": "Call Rahul", "time": "19:00"})
    again = s.apply("req2", "s1", "set_reminder", {"text": "call rahul", "time": "19:00"})
    assert again.get("existing") and len(s.reminders("s1")) == 1


def test_the_message_gateway_sends_every_time_it_is_called(tmp_path):
    s = Store(tmp_path / "d.db")
    s.gateway_send("s1", "Rahul", "Running late")
    s.gateway_send("s1", "Rahul", "Running late")
    assert len(s.outbox("s1")) == 2, "no idempotency there: that is why it is never retried"
