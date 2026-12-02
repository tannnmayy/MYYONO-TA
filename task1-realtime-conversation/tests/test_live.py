"""Task 1 against the real Gemini API: streaming, history, interruptions, corrections, stale output.

Each test drives the real server over the browser's WebSocket protocol and then reads what the server holds
(GET /api/session/<id>) to check what was stored, not only what was shown.
"""

from __future__ import annotations

import asyncio
import re

from conftest import Chat, run, session_view

LONG = "Write a 400-word story about a lighthouse keeper and a storm. Plain prose, no title."


def test_reply_streams_in_pieces_with_timings(server):
    async def go():
        c = await Chat(server).connect()
        r = await c.ask("Say hello and tell me one fact about the Moon, in two sentences.")
        await c.close()
        return c, r
    c, r = run(go())
    deltas = [m for m in c.log if m["type"] == "delta" and m["turn"] == r["turn"]]
    assert r["end"]["status"] == "complete"
    assert r["text"].strip(), "the reply has words"
    assert len(deltas) >= 1
    assert r["end"]["first_text_s"] is not None and r["end"]["first_text_s"] < 15
    print("first words %.2f s, done %.2f s, %d pieces, model %s" % (
        r["end"]["first_text_s"], r["end"]["total_s"], len(deltas), r["end"]["model"]))


def test_history_gives_context(server):
    async def go():
        c = await Chat(server).connect()
        await c.ask("My sister Meera lives in Pune and works as an architect.")
        r = await c.ask("Which city does she live in, and what does she do? One short sentence.")
        await c.close()
        return c, r
    c, r = run(go())
    assert "pune" in r["text"].lower()
    assert "architect" in r["text"].lower()
    turns = session_view(server, c.sid)["history"]["turns"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]


def test_stop_keeps_only_what_was_shown(server):
    async def go():
        c = await Chat(server).connect()
        start = len(c.log)
        await c.send(type="message", text=LONG)
        first = await c.wait(lambda m: m["type"] == "delta", 60, since=start)
        await asyncio.sleep(0.3)
        await c.send(type="stop")
        end = await c.wait(lambda m: m["type"] == "turn_end" and m["turn"] == first["turn"], 30, since=start)
        await asyncio.sleep(1.5)       # any late pieces would arrive now
        await c.close()
        return c, first["turn"], end
    c, turn, end = run(go())
    assert end["status"] == "stopped" and end["stored"]
    end_at = next(i for i, m in enumerate(c.log) if m["type"] == "turn_end" and m["turn"] == turn)
    assert not [m for m in c.log[end_at:] if m["type"] == "delta" and m["turn"] == turn], "no piece after the end"
    shown = c.text_of(turn)
    turns = session_view(server, c.sid)["history"]["turns"]
    assert turns[-1]["role"] == "assistant" and turns[-1]["status"] == "stopped"
    assert turns[-1]["text"] == shown.rstrip(), "the history holds exactly what was shown"
    assert len(shown) < 1500, "it really stopped part-way"
    print("stopped %.1f ms after Stop; %d characters were shown and kept" % (end["stop_ms"], len(shown)))


def test_new_message_mid_reply_cuts_it_and_the_next_reply_knows(server):
    async def go():
        c = await Chat(server).connect()
        start = len(c.log)
        await c.send(type="message", text=LONG)
        first = await c.wait(lambda m: m["type"] == "delta", 60, since=start)
        await asyncio.sleep(0.3)
        r = await c.ask("Stop, change of plan: make it a two-sentence story about a friendly dragon instead.")
        await c.close()
        return c, first["turn"], r
    c, cut_turn, r = run(go())
    cut_end = next(m for m in c.log if m["type"] == "turn_end" and m["turn"] == cut_turn)
    assert cut_end["status"] == "cut_off"
    turns = session_view(server, c.sid)["history"]["turns"]
    roles = [(t["role"], t["status"]) for t in turns]
    assert roles == [("user", "complete"), ("assistant", "cut_off"), ("user", "complete"), ("assistant", "complete")]
    assert turns[1]["text"] == c.text_of(cut_turn).rstrip()
    assert r["end"]["status"] == "complete"
    assert "dragon" in r["text"].lower()          # the new instruction is followed (it may reuse the old setting:
    assert len(r["text"]) < 600                     # "a dragon in the lighthouse tower" is fine), and short, as asked


def test_correction_before_any_words_joins_the_request(server):
    """Task 2's example, at the conversation level: the correction comes before any reply was shown."""
    async def go():
        c = await Chat(server).connect()
        start = len(c.log)
        await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
        await asyncio.sleep(0.25)
        r = await c.ask("Actually, make that 7 PM.")
        await c.close()
        return c, start, r
    c, start, r = run(go())
    first_end = next(m for m in c.log[start:] if m["type"] == "turn_end")
    assert first_end["status"] == "cut_off" and not first_end["stored"], "the first reply never reached the user"
    joined = [m for m in c.log if m["type"] == "user" and m["joined"]]
    assert joined, "the correction joined the open request"
    view = session_view(server, c.sid)
    assert view["history"]["turns"][0]["text"] == "Remind me to call Rahul at 6 PM.\nActually, make that 7 PM."
    assert [x["time"] for x in view["reminders"]] == ["19:00"], view["reminders"]
    assert not [m for m in c.log if m["type"] == "action" and m["result"].get("reminder", {}).get("time") == "18:00"]


def test_correction_after_the_action_ran_changes_it_not_doubles_it(server):
    """The 6 PM reminder was already saved when the user corrected it: the outcome is one reminder, at 7 PM."""
    async def go():
        c = await Chat(server).connect()
        start = len(c.log)
        await c.send(type="message", text="Remind me to call Rahul at 6 PM.")
        await c.wait(lambda m: m["type"] == "action" and m["result"].get("status") == "ok", 60, since=start)
        r = await c.ask("Actually, make that 7 PM.")
        await asyncio.sleep(0.5)
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(server, c.sid)
    assert [x["time"] for x in view["reminders"]] == ["19:00"], view["reminders"]
    assert len(view["reminders"]) == 1, "changed, not doubled"
    assert r["end"]["status"] == "complete"


def test_reconnecting_keeps_the_conversation(server):
    async def go():
        c = await Chat(server).connect()
        await c.ask("Remember this code word for me: PELICAN.")
        sid = c.sid
        await c.close()
        await asyncio.sleep(0.3)
        c2 = await Chat(server).connect(sid)
        r = await c2.ask("What was the code word? Answer with the word only.")
        await c2.close()
        return c2, sid, r
    c2, sid, r = run(go())
    assert c2.sid == sid
    assert len(c2.welcome["history"]["turns"]) == 2, "the history came back on reconnect"
    assert "pelican" in r["text"].lower()


def test_voice_barge_in_keeps_only_what_was_heard(server):
    """Voice: the whole reply was written, but the voice had read out only its first 40 characters when the user
    talked over it. Only those 40 stay in the history."""
    async def go():
        c = await Chat(server).connect()
        r = await c.ask("Describe the city of Jaipur in about 80 words.")
        await c.send(type="interrupt", turn=r["turn"], heard=40)
        heard = await c.wait(lambda m: m["type"] == "heard", 10)
        await c.close()
        return c, r, heard
    c, r, heard = run(go())
    assert len(r["text"]) > 60
    turns = session_view(server, c.sid)["history"]["turns"]
    assert turns[-1]["status"] == "cut_off"
    assert turns[-1]["text"] == r["text"][:40].rstrip() == heard["text"]


def test_old_turns_fold_into_a_summary_that_keeps_the_facts(small_server):
    async def go():
        c = await Chat(small_server).connect()
        await c.ask("My dog is called Bruno and he is a beagle. Reply in one short sentence.")
        for q in ("Name one planet. One word.", "Name one colour. One word.", "Name one fruit. One word."):
            await c.ask(q)
        await c.wait(lambda m: m["type"] == "summary", 60)
        r = await c.ask("What is my dog's name and breed? One short sentence.")
        await c.close()
        return c, r
    c, r = run(go())
    view = session_view(small_server, c.sid)["history"]
    summary = next(m for m in c.log if m["type"] == "summary")
    assert summary["ok"] and "bruno" in summary["summary"].lower()
    assert all("Bruno" not in t["text"] for t in view["turns"] if t["role"] == "user"), "the dog turn was folded away"
    assert "bruno" in r["text"].lower() and "beagle" in r["text"].lower()
    print("summary:", summary["summary"])
