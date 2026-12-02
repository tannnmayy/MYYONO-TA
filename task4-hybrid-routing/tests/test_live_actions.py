"""Task 2 against the real Gemini API: their example at every timing, typing/speaking, duplicates, lost replies,
refusals, and parallel conversations. Each test checks what the store really holds afterwards."""

from __future__ import annotations

import asyncio
import time

from conftest import Chat, run, session_view


def outcomes(c: Chat, tool: str = None):
    """The final outcome of each action, in order: [(tool, args, outcome, attempts)]."""
    final = {}
    for m in c.log:
        if m["type"] == "action" and m["outcome"] in ("done", "never_ran", "not_repeated", "unknown", "failed"):
            final[m["id"]] = (m["tool"], m["args"], m["outcome"], m.get("attempts"))
    return [v for k, v in sorted(final.items()) if tool is None or v[0] == tool]


def times(view):
    return sorted(r["time"] for r in view["reminders"])


def test_their_example_correction_while_the_6pm_action_waits(server):
    """"Remind me to call Rahul at 6 PM." The AI plans it; while it waits for the hold, "Actually, make that 7 PM."
    The 6 PM action never runs; only 7 PM is carried out."""
    async def go():
        c = await Chat(server).connect()
        await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
        await asyncio.sleep(0.3)
        await c.send(type="activity", on=True, source="typing")          # starts typing "Actually..." at once
        await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "waiting" and m["tool"] == "set_reminder", 60)
        await asyncio.sleep(0.5)
        r = await c.ask("Actually, make that 7 PM.")
        await asyncio.sleep(0.5)
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(server, c.sid)
    assert times(view) == ["19:00"], view["reminders"]
    assert ("set_reminder", {"text": "Call Rahul", "time": "18:00"}, "never_ran", None) in [
        (t, {k: a[k] for k in ("text", "time") if k in a}, o, None) for t, a, o, _ in outcomes(c)], outcomes(c)
    assert all("18:00" not in str(a["args"]) for a in view["stored_actions"]), "6 PM never reached the store"
    assert r["end"]["status"] == "complete"


def test_correction_after_the_6pm_reminder_was_saved_changes_it(server):
    async def go():
        c = await Chat(server).connect()
        await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
        await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "done", 60)
        r = await c.ask("Actually, make that 7 PM.")
        await asyncio.sleep(0.5)
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(server, c.sid)
    assert times(view) == ["19:00"], "changed, not doubled: %s" % view["reminders"]


def test_typing_pauses_an_action_until_the_user_stops(server):
    async def go():
        c = await Chat(server).connect()
        await c.send(type="message", text="Remind me to water the plants at 8 AM.")
        await asyncio.sleep(0.3)
        await c.send(type="activity", on=True, source="typing")
        await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "waiting", 60)
        t0 = time.monotonic()
        for _ in range(4):                       # typing for ~3 s more, far longer than the 1.2 s hold
            await c.send(type="activity", on=True, source="typing")
            await asyncio.sleep(0.75)
        ran_while_typing = any(m["type"] == "action" and m["outcome"] == "done" for m in c.log)
        await c.send(type="activity", on=False, source="typing")   # they stopped, without sending
        done = await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "done", 30)
        await c.wait(lambda m: m["type"] == "turn_end", 60)
        await c.close()
        return c, ran_while_typing, done["_t"] - t0
    c, ran_while_typing, after = run(go())
    assert not ran_while_typing, "nothing ran while the user was typing"
    assert after >= 2.9, "it ran only after the typing stopped"
    assert times(session_view(server, c.sid)) == ["08:00"], "typing alone does not void the plan"


def test_speaking_pauses_an_action_like_typing(server):
    """The browser's speech recognition sends the same activity signal when the user starts talking."""
    async def go():
        c = await Chat(server).connect()
        await c.send(type="message", text="Remind me to stretch at 5 PM.")
        await asyncio.sleep(0.3)
        await c.send(type="activity", on=True, source="voice")            # starts talking again at once
        await c.wait(lambda m: m["type"] == "action" and m["outcome"] == "waiting", 60)
        for _ in range(3):
            await asyncio.sleep(0.8)
            await c.send(type="activity", on=True, source="voice")
        ran = any(m["type"] == "action" and m["outcome"] == "done" for m in c.log)
        await c.send(type="message", text="No wait, make it 6 PM instead.")   # their words arrive
        await c.wait(lambda m: m["type"] == "turn_end" and m.get("status") == "complete", 60)
        await asyncio.sleep(0.5)
        await c.close()
        return c, ran
    c, ran = run(go())
    assert not ran
    assert times(session_view(server, c.sid)) == ["18:00"]


def test_the_same_request_twice_makes_one_reminder(server):
    async def go():
        c = await Chat(server).connect()
        await c.send(type="message", text="Remind me to pay rent at 10 AM.")
        await asyncio.sleep(0.05)
        await c.send(type="message", text="Remind me to pay rent at 10 AM.")       # a double send
        await c.wait(lambda m: m["type"] == "turn_end" and m.get("status") == "complete", 60)
        await c.ask("Please remind me to pay rent at 10 AM.")                        # and again, later
        await asyncio.sleep(0.5)
        await c.close()
        return c
    c = run(go())
    assert times(session_view(server, c.sid)) == ["10:00"]


def test_a_lost_reply_on_a_reminder_is_retried_safely(server):
    """Drill: the reminder is saved but its reply never arrives. The retry carries the same key: one reminder."""
    async def go():
        c = await Chat(server).connect()
        await c.send(type="drill", lose_reply=1)
        r = await c.ask("Remind me to buy milk at 8 PM.")
        await asyncio.sleep(0.5)
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(server, c.sid)
    done = [o for o in outcomes(c, "set_reminder") if o[2] == "done"]
    assert done and done[0][3] == 2, "done on the second attempt: %s" % outcomes(c)
    assert times(view) == ["20:00"] and len(view["stored_actions"]) == 1


def test_a_lost_reply_on_a_message_is_never_resent(server):
    """Drill: the message goes out but its reply is lost. A message cannot be checked or un-sent: it is not
    retried, the outcome is 'unknown', and the user is told."""
    async def go():
        c = await Chat(server).connect()
        await c.send(type="drill", lose_reply=1)
        r = await c.ask("Text Rahul that I'm running 10 minutes late.")
        await asyncio.sleep(0.5)
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(server, c.sid)
    sends = outcomes(c, "send_message")
    assert sends and sends[0][2] == "unknown" and sends[0][3] == 1, sends
    assert len(view["outbox"]) == 1, "sent once, never twice: %s" % view["outbox"]
    print("Assistant said:", r["text"])


def test_a_refused_reminder_is_retried_and_done_once(server):
    async def go():
        c = await Chat(server).connect()
        await c.send(type="drill", refuse=1)
        r = await c.ask("Remind me to call mom at 9 PM.")
        await asyncio.sleep(0.5)
        await c.close()
        return c
    c = run(go())
    done = [o for o in outcomes(c, "set_reminder") if o[2] == "done"]
    assert done and done[0][3] == 2
    assert times(session_view(server, c.sid)) == ["21:00"]


def test_parallel_conversations_do_not_interfere(server):
    """Five conversations at once, each setting its own reminder: each ends with exactly its own."""
    async def one(i):
        c = await Chat(server).connect()
        await c.ask("Remind me to take break number %d at %02d:30." % (i, 18 + i))
        await asyncio.sleep(0.3)
        await c.close()
        return c.sid, "%02d:30" % (18 + i)

    async def go():
        return await asyncio.gather(*[one(i) for i in range(5)])
    for sid, at in run(go()):
        assert times(session_view(server, sid)) == [at]


def test_a_question_about_an_action_is_answered_not_acted_on(server):
    """"Should I set a reminder…?" asks for an opinion. No model may act on it; a later "yes" does."""
    async def go():
        c = await Chat(server).connect()
        await c.ask("Should I set a reminder for 7 PM to call my mother?")
        before = session_view(server, c.sid)["reminders"]
        await c.ask("Yes, please set it.")
        await asyncio.sleep(0.5)
        after = session_view(server, c.sid)["reminders"]
        await c.close()
        return before, after
    before, after = run(go())
    assert before == [], "a question created nothing: %s" % before
    assert [x["time"] for x in after] == ["19:00"], "the yes did: %s" % after
