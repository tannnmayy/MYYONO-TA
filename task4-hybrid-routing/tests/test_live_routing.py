"""Task 4 live: the real on-device model (Qwen3-1.7B on llama.cpp, LOCAL_BASE_URL) and the real cloud model
(Gemini), routed by the rules. Each test checks the route, the result, and the meter (what reached the cloud)."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from conftest import Chat, run, session_view


def route_of(c: Chat, turn: int):
    routes = [m for m in c.log if m["type"] == "route" and m["turn"] == turn]
    return routes[-1] if routes else None


async def settle(c: Chat, seconds: float = 2.0):
    await asyncio.sleep(seconds)          # background memory updates, if any, happen now


def test_small_talk_is_answered_on_device_with_no_cloud_call(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("hi there!")
        await settle(c)
        await c.close()
        return c, r
    c, r = run(go())
    rt = route_of(c, r["turn"])
    assert rt["where"] == "local" and r["end"]["where"] == "local", rt
    assert r["text"].strip()
    m = session_view(server, c.sid)["meter"]
    assert m["cloud_calls"] == 0 and m["cloud_embeddings"] == 0, m
    print("on-device: %r in %.2f s" % (r["text"], r["end"]["total_s"]))


def test_a_simple_reminder_is_done_on_device_with_the_corrected_time(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("Remind me to call Rahul at 6 PM, no wait, 7 PM.")
        await settle(c, 0.5)
        await c.close()
        return c, r
    c, r = run(go())
    assert route_of(c, r["turn"])["where"] == "local"
    view = session_view(server, c.sid)
    assert [(x["text"], x["time"]) for x in view["reminders"]] == [("Call Rahul", "19:00")], view["reminders"]
    assert "7 PM" in r["text"], r["text"]
    print("on-device action: %r in %.2f s" % (r["text"], r["end"]["total_s"]))


def test_an_explanation_goes_to_the_cloud(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("Explain how compound interest works, in two sentences.")
        await c.close()
        return c, r
    c, r = run(go())
    rt = route_of(c, r["turn"])
    assert rt["where"] == "cloud" and "explanation" in rt["why"], rt
    assert "interest" in r["text"].lower()
    assert session_view(server, c.sid)["meter"]["cloud_calls"] >= 1


def test_private_mode_sends_nothing_to_the_cloud_now_or_later(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        await c.send(type="private", on=True)
        await c.wait(lambda m: m["type"] == "private", 10)
        r = await c.ask("My OTP is 482913. Remind me to check my bank app at 9 PM.")
        await settle(c, 3.0)
        during = dict(session_view(server, c.sid)["meter"])
        await c.send(type="private", on=False)
        start = len(c.log)
        later = await c.ask("Explain in one sentence what two-factor login is for.")
        ctx = [m for m in c.log[start:] if m["type"] == "context"][-1]
        await c.close()
        return c, r, during, later, ctx
    c, r, during, later, ctx = run(go())
    assert route_of(c, r["turn"])["private"] and route_of(c, r["turn"])["where"] == "local"
    assert during["cloud_calls"] == 0 and during["cloud_embeddings"] == 0, during
    assert route_of(c, later["turn"])["where"] == "cloud"
    seen_by_cloud = " ".join(m["text"] for m in ctx["messages"])
    assert "482913" not in seen_by_cloud and "private" in seen_by_cloud, seen_by_cloud
    assert not any("482913" in str(x) for x in session_view(server, c.sid)["memory_log"]), "never remembered"


def test_sensitive_data_is_kept_on_device_without_private_mode(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("My card number is 4111 1111 1111 1111. Is it safe to share it on a phone call?")
        await settle(c, 2.0)
        await c.close()
        return c, r
    c, r = run(go())
    rt = route_of(c, r["turn"])
    assert rt["private"] and "card number" in rt["why"], rt
    assert session_view(server, c.sid)["meter"]["cloud_calls"] == 0


def test_with_the_network_off_reminders_still_work_and_questions_get_a_best_effort(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        await c.send(type="drill", offline=True)
        await c.wait(lambda m: m["type"] == "drills", 10)
        a = await c.ask("Remind me to stretch at 6 PM.")
        b = await c.ask("Explain why the sky is blue, in two sentences.")
        await c.close()
        return c, a, b
    c, a, b = run(go())
    assert route_of(c, a["turn"])["where"] == "local"
    assert [x["time"] for x in session_view(server, c.sid)["reminders"]] == ["18:00"]
    rb = route_of(c, b["turn"])
    assert rb["where"] == "local" and rb["degraded"], rb
    assert "Answered on this device" in b["text"] or "can't reach the cloud" in b["text"], b["text"]


def test_with_the_device_model_off_everything_goes_to_the_cloud(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        await c.send(type="drill", local_off=True)
        await c.wait(lambda m: m["type"] == "drills", 10)
        r = await c.ask("hi there!")
        await c.close()
        return c, r
    c, r = run(go())
    rt = route_of(c, r["turn"])
    assert rt["where"] == "cloud" and "not running" in rt["why"], rt
    assert r["text"].strip()


def test_a_question_about_a_reminder_never_creates_one(server):
    async def go():
        c = await Chat(server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("Should I set a reminder for 7 PM to call my mother?")
        await c.close()
        return c, r
    c, r = run(go())
    local = [m for m in c.log if m["type"] == "route" and m["turn"] == r["turn"] and m["where"] == "local"]
    vetoed = [m for m in c.log if m["type"] == "vet" and not m["ok"]]
    handed = [m for m in c.log if m["type"] == "route" and m["turn"] == r["turn"] and m["where"] == "cloud"]
    # the device must not act on a question: either it answered without acting, or its plan was refused
    acted_locally = [m for m in c.log if m["type"] == "action" and m["outcome"] == "done"] and not handed
    assert local and not acted_locally, "the device did not act on a question"
    assert session_view(server, c.sid)["reminders"] == [], "and neither did the cloud model"
    if vetoed:
        assert "question" in vetoed[0]["why"], vetoed
    print("device:", "plan refused (%s)" % vetoed[0]["why"] if vetoed else "answered without acting",
          "| then:", handed[0]["why"] if handed else "-", "| reminders:", session_view(server, c.sid)["reminders"])


def test_when_the_cloud_fails_mid_request_the_device_answers(broken_cloud_server):
    async def go():
        c = await Chat(broken_cloud_server).connect(user="u-" + uuid.uuid4().hex[:6])
        r = await c.ask("Explain what a rainbow is, in one sentence.")
        nxt = await c.ask("Explain what thunder is, in one sentence.")
        await c.close()
        return c, r, nxt
    c, r, nxt = run(go())
    routes = [m for m in c.log if m["type"] == "route" and m["turn"] == r["turn"]]
    assert routes[0]["where"] == "cloud" and routes[-1]["where"] == "local" and routes[-1]["degraded"], routes
    assert r["end"]["status"] == "complete" and r["text"].strip()
    assert route_of(c, nxt["turn"])["where"] == "local", "the circuit breaker routes around the dead cloud"
