"""Task 3's scenarios against the real Gemini API (chat, extractor and embeddings). Each checks the memory store
itself (GET /api/session/<id>), not only what the assistant said."""

from __future__ import annotations

import asyncio
import uuid

from conftest import Chat, run, session_view


async def say(c: Chat, text: str):
    """Ask, then wait until the memory has been updated from that exchange."""
    start = len(c.log)
    r = await c.ask(text)
    await c.wait(lambda m: m["type"] == "memories", 60, since=start)
    return r


def live(view):
    return {m["key"]: m for m in view["memories"]}


def test_scenario_1_a_preference_is_remembered_in_a_new_conversation(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "I'm vegetarian, and I'm allergic to peanuts.")
        await a.close()
        b = await Chat(server).connect(user=user)                 # a new conversation, same user
        r = await b.ask("Suggest one dinner dish for me tonight. Just name it in one short line.")
        await b.close()
        return a, b, r
    a, b, r = run(go())
    assert a.sid != b.sid and len(b.welcome["history"]["turns"]) == 0, "a fresh conversation"
    mem = live(session_view(server, b.sid))
    assert "vegetarian" in mem.get("diet", {}).get("value", "").lower(), mem
    assert any("peanut" in m["value"].lower() for m in mem.values()), mem
    used = next(m for m in b.log if m["type"] == "memory_used")
    assert any(x["key"] == "diet" for x in used["items"]), used
    text = r["text"].lower()
    assert not any(w in text for w in ("chicken", "mutton", "fish", "beef", "pork", "prawn", "peanut")), text
    print("dish:", r["text"].strip())


def test_scenario_2_a_correction_replaces_the_old_value(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "My sister Priya's birthday is on 12 March.")
        await say(a, "Sorry, I got that wrong. Her birthday is on 21 March.")
        await a.close()
        b = await Chat(server).connect(user=user)
        r = await b.ask("When is my sister's birthday? Answer with the date only.")
        await b.close()
        return a, b, r
    a, b, r = run(go())
    view = session_view(server, b.sid)
    birthdays = [m for m in view["memories"] if "march" in m["value"].lower()]
    assert len(birthdays) == 1 and "21" in birthdays[0]["value"], view["memories"]
    old = [m for m in view["memory_log"] if "12" in m["value"] and "march" in m["value"].lower()]
    assert old and all(not m["active"] and m["superseded_by"] for m in old), "the old value is kept, superseded"
    assert "21" in r["text"] and "12" not in r["text"], r["text"]


def test_scenario_3_temporary_and_persistent_facts(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "I live in Pune. This weekend I'm in Delhi for a friend's wedding.")
        await a.close()
        b = await Chat(server).connect(user=user)
        now_r = await b.ask("Which city am I in right now? Answer with one word.")
        await b.close()
        c = await Chat(server).connect(user=user)
        await c.send(type="drill", clock_offset_days=7)            # a week later: the weekend is over
        await c.wait(lambda m: m["type"] == "memories", 10)
        later_r = await c.ask("Which city am I in right now? Answer with one word.")
        await c.close()
        return b, c, now_r, later_r
    b, c, now_r, later_r = run(go())
    mem = live(session_view(server, b.sid))
    persistent = [m for m in mem.values() if m["kind"] == "persistent" and "pune" in m["value"].lower()]
    temporary = [m for m in mem.values() if m["kind"] == "temporary" and "delhi" in m["value"].lower()]
    assert persistent and temporary and temporary[0]["expires_at"], mem
    assert "delhi" in now_r["text"].lower(), now_r["text"]
    assert "pune" in later_r["text"].lower() and "delhi" not in later_r["text"].lower(), later_r["text"]
    later_used = next(m for m in c.log if m["type"] == "memory_used")
    assert not any("delhi" in x["value"].lower() for x in later_used["items"]), "an expired fact is never retrieved"


def test_scenario_4_a_correction_inside_one_sentence_saves_only_the_final_value(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "My manager's name is Arjun, no wait, sorry, it's Karan.")
        await a.close()
        return a
    a = run(go())
    view = session_view(server, a.sid)
    assert any("karan" in m["value"].lower() for m in view["memories"]), view["memories"]
    assert not any("arjun" in m["value"].lower() for m in view["memory_log"]), "Arjun was never written at all"


def test_scenario_5_forget_and_a_contradiction_is_asked_not_overwritten(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "I'm vegetarian, and I'm allergic to peanuts.")
        await say(a, "Please forget that I'm allergic to peanuts, that turned out to be wrong.")
        start = len(a.log)
        await say(a, "I had a chicken burger for lunch yesterday, it was great.")
        nxt = await a.ask("What should I cook tonight? One line.")
        await a.close()
        return a, start, nxt
    a, start, nxt = run(go())
    view = session_view(server, a.sid)
    mem = live(view)
    assert not any("peanut" in m["value"].lower() for m in mem.values()), "forgotten"
    assert "vegetarian" in mem.get("diet", {}).get("value", "").lower(), "not overwritten silently: %s" % mem
    asked = [m for m in a.log[start:] if m["type"] == "memory_confirm"]
    assert asked, "the contradiction was flagged to ask about"
    print("asked:", asked[0].get("question"), "| next reply:", nxt["text"].strip())


def test_retrieval_picks_what_is_relevant(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "Some facts about me: I'm vegetarian. My sister Meera's birthday is 4 July. "
                     "I work as a data engineer at Infosys. I love playing badminton.")
        await a.close()
        b = await Chat(server).connect(user=user)
        await b.ask("Any idea for a gift for my sister?")
        used_gift = next(m for m in b.log if m["type"] == "memory_used")
        await b.close()
        return used_gift
    used = run(go())
    scored = [x for x in used["items"] if x["score"] is not None]
    assert used["mode"] == "embeddings" and scored, used
    top = scored[0]
    assert "sister" in top["key"] or "meera" in top["value"].lower() or "july" in top["value"].lower(), scored
    print("ranked:", [(x["key"], x["score"]) for x in scored])


def test_scenario_6_a_habit_noticed_across_conversations_becomes_long_term(server):
    """Never stated, only shown: the user asks about Python in three separate conversations. It is noticed each
    time (short-term), becomes long-term on the third, and a fourth conversation uses it."""
    user = "u-" + uuid.uuid4().hex[:6]
    questions = ["How do I reverse a list in Python? One line.",
                 "What does a Python dictionary comprehension look like? One line.",
                 "How do I read a CSV file in Python? One line."]

    async def go():
        seen = []
        for q in questions:                                   # three separate conversations
            c = await Chat(server).connect(user=user)
            await say(c, q)
            view = session_view(server, c.sid)
            seen.append(([o for o in view["observations"] if "python" in o["key"]],
                         [m for m in view["memories"] if "python" in m["key"]]))
            await c.close()
        d = await Chat(server).connect(user=user)
        r = await d.ask("Suggest one small weekend project for me. One sentence.")
        used = next(m for m in d.log if m["type"] == "memory_used")
        await d.close()
        return seen, r, used
    seen, r, used = run(go())
    (obs1, mem1), (obs2, mem2), (obs3, mem3) = seen
    assert obs1 and obs1[0]["seen"] == 1 and not mem1, "1st conversation: noticed, short-term only"
    assert obs2 and obs2[0]["seen"] == 2 and not mem2, "2nd: noticed again, still short-term"
    assert mem3 and mem3[0]["kind"] == "persistent" and "noticed in 3" in mem3[0]["source"], "3rd: long-term"
    assert any("python" in x["key"] for x in used["items"]), "a later conversation retrieves it"
    print("learned:", mem3[0]["key"], "=", mem3[0]["value"], "| suggestion:", r["text"].strip())


def test_scenario_7_a_stated_fact_is_long_term_at_once_and_reinforced_by_later_signs(server):
    user = "u-" + uuid.uuid4().hex[:6]

    async def go():
        a = await Chat(server).connect(user=user)
        await say(a, "I go to the gym every morning before work.")
        await a.close()
        b = await Chat(server).connect(user=user)
        await say(b, "Just got back from the gym, legs are sore! What's a good stretch for sore legs? One line.")
        view = session_view(server, b.sid)
        await b.close()
        return view
    view = run(go())
    gym = [m for m in view["memories"] if "gym" in m["key"] or "gym" in m["value"].lower()]
    assert len(gym) == 1 and gym[0]["kind"] == "persistent", view["memories"]
    print("gym memory:", gym[0]["key"], "=", gym[0]["value"], "| confirmed", gym[0]["confirmed"])
