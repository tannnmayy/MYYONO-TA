"""The memory store's rules, checked directly (no model): one live value per key, corrections, expiry, forgetting,
idempotent writes, and how retrieval ranks."""

from __future__ import annotations

import asyncio
import sqlite3
import time

import pytest

from app.memory import MemoryStore, cosine, expiry, norm_key, parse_ops, retrieve


def remember(s, key, value, kind="persistent", op="k", now=None, expires_at=None, vec=None, user="u1"):
    return s.apply(op, user, "remember", {"key": key, "value": value, "kind": kind, "expires_at": expires_at},
                   vec, now or time.time())


def test_a_correction_keeps_one_live_value_and_the_old_one_on_record(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    remember(s, "sister.birthday", "12 March", op="a")
    out = remember(s, "sister.birthday", "21 March", op="b")
    assert out["previous"] == "12 March"
    live = [m for m, _ in s.live("u1", time.time())]
    assert [(m["key"], m["value"]) for m in live] == [("sister.birthday", "21 March")]
    rows = s.everything("u1")
    assert [(r["value"], r["active"]) for r in rows] == [("12 March", False), ("21 March", True)]
    assert rows[0]["superseded_by"] == rows[1]["id"]


def test_the_database_refuses_two_live_values_for_one_key(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    remember(s, "diet", "vegetarian")
    with pytest.raises(sqlite3.IntegrityError):
        s._conn().execute("INSERT INTO memories (user, key, value, kind, created) VALUES ('u1', 'diet', 'vegan', "
                          "'persistent', 0)")


def test_the_same_write_twice_happens_once(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    a = remember(s, "manager", "Karan", op="same")
    b = remember(s, "manager", "Karan", op="same")
    assert b.get("deduplicated") and len(s.everything("u1")) == 1
    c = remember(s, "manager", "Karan", op="other")        # a new operation, same fact
    assert "unchanged" in c["note"] and len(s.everything("u1")) == 1


def test_a_temporary_fact_stops_being_true_when_it_expires(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    remember(s, "home_city", "Pune", op="a", now=now)
    remember(s, "current_location", "Delhi", kind="temporary", op="b", now=now, expires_at=now + 3 * 86400)
    assert {m["key"] for m, _ in s.live("u1", now)} == {"home_city", "current_location"}
    assert {m["key"] for m, _ in s.live("u1", now + 7 * 86400)} == {"home_city"}


def test_forget_and_delete(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    remember(s, "allergies", "peanuts", op="a")
    remember(s, "diet", "vegetarian", op="b")
    s.apply("c", "u1", "forget_memory", {"key": "allergies"}, None, time.time())
    diet = next(m for m, _ in s.live("u1", time.time()) if m["key"] == "diet")
    assert s.delete("u1", diet["id"], time.time())
    assert s.live("u1", time.time()) == []


def test_users_do_not_see_each_others_memories(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    remember(s, "diet", "vegetarian", user="u1", op="a")
    remember(s, "diet", "vegan", user="u2", op="b")
    assert [m["value"] for m, _ in s.live("u1", time.time())] == ["vegetarian"]


def test_keys_and_expiry_are_cleaned():
    assert norm_key("Sister Birthday") == "sister_birthday" and norm_key("sister.birthday") == "sister.birthday"
    now = time.time()
    assert expiry({"expires": "not a date"}, now) == pytest.approx(now + 86400, abs=2)
    assert expiry({"expires": "2001-01-01T00:00"}, now) is None
    assert parse_ops('{"operations": [{"op": "set", "key": "diet", "value": "vegan"}, {"op": "x"}]}') == [
        {"op": "set", "key": "diet", "value": "vegan"}]


class FakeEmbedder:
    """Retrieval's ranking with fixed vectors (the live tests use the real embedding model)."""
    def __init__(self, q=None, fail=False):
        self.q, self.fail = q, fail

    async def embed(self, texts, task_type, timeout_s=3.0, **kw):
        if self.fail:
            raise RuntimeError("offline")
        return [self.q]


def test_retrieval_ranks_by_meaning_and_always_keeps_core_and_temporary(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    remember(s, "diet", "vegetarian", op="a", vec=[1.0, 0.0, 0.0])
    remember(s, "sister.birthday", "21 March", op="b", vec=[0.0, 1.0, 0.0])
    remember(s, "home_city", "Pune", op="c", vec=[0.0, 0.0, 1.0])
    remember(s, "current_location", "Delhi", kind="temporary", op="d", vec=[0.0, 0.0, 1.0], expires_at=now + 3600)
    used, mode = asyncio.run(retrieve(s, FakeEmbedder(q=[0.9, 0.1, 0.0]), "u1", "dinner ideas?", now))
    keys = [m["key"] for m, _, _ in used]
    relevant = [m["key"] for m, score, _ in used if score is not None]
    assert mode == "embeddings" and relevant[0] == "diet"
    assert "sister.birthday" not in keys, "irrelevant facts stay out"
    assert {"home_city", "current_location"} <= set(keys), "core and temporary facts are always in"


def test_retrieval_without_embeddings_falls_back_rather_than_failing(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    remember(s, "diet", "vegetarian", op="a", vec=[1.0, 0.0])
    used, mode = asyncio.run(retrieve(s, FakeEmbedder(fail=True), "u1", "dinner?", time.time()))
    assert mode.startswith("fallback") and [m["key"] for m, _, _ in used] == ["diet"]


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0 and cosine([1, 0], [0, 1]) == 0.0


# -- consolidation: noticed patterns become long-term only with evidence ---------------------------------
def observe(s, key, value, conversation, op, now, user="u1"):
    return s.apply(op, user, "observe", {"key": key, "value": value, "conversation": conversation}, None, now)


def test_a_pattern_seen_in_one_conversation_stays_short_term(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    for i in range(3):                                   # asked three times, but in the same conversation
        out = observe(s, "interest.python", "asks about Python", "conv-A", "o%d" % i, now + i)
    assert out["observed"] == 1 and not s.live("u1", now + 5)
    assert s.observations("u1", now + 5) == [{"key": "interest.python", "value": "asks about Python", "seen": 1,
                                              "needed": 3}]


def test_seen_in_three_separate_conversations_it_becomes_long_term(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    observe(s, "interest.python", "asks about Python", "conv-A", "o1", now)
    observe(s, "interest.python", "asks about Python", "conv-B", "o2", now + 3600)
    out = observe(s, "interest.python", "asks about Python programming", "conv-C", "o3", now + 7200)
    assert out.get("promoted")
    [(m, _)] = s.live("u1", now + 7300)
    assert (m["key"], m["kind"], m["confirmed"]) == ("interest.python", "persistent", 3)
    assert m["source"] == "noticed in 3 conversations"
    assert s.observations("u1", now + 7300) == [], "no longer short-term"


def test_a_pattern_matching_long_term_memory_reinforces_it_instead_of_duplicating(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    remember(s, "habit.gym", "goes to the gym every morning", op="a", now=now)     # stated outright
    out = observe(s, "habit.gym", "mentions the gym", "conv-B", "o1", now + 60)
    assert out.get("reinforced")
    [(m, _)] = s.live("u1", now + 120)
    assert m["value"] == "goes to the gym every morning" and m["confirmed"] == 2, "one memory, confirmed twice"


def test_old_evidence_fades(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    observe(s, "interest.chess", "asks about chess", "conv-A", "o1", now)
    observe(s, "interest.chess", "asks about chess", "conv-B", "o2", now + 86400)
    later = now + 60 * 86400                              # two months on: the earlier sightings no longer count
    out = observe(s, "interest.chess", "asks about chess", "conv-C", "o3", later)
    assert out["observed"] == 1 and not out.get("promoted") and s.live("u1", later) == []


def test_a_deleted_or_forgotten_habit_is_never_learned_again(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    now = time.time()
    for i, conv in enumerate("ABC"):
        observe(s, "interest.python", "asks about Python", conv, "o%d" % i, now + i)
    [(m, _)] = s.live("u1", now + 10)
    assert s.delete("u1", m["id"], now + 11)
    for i, conv in enumerate("DEF"):
        out = observe(s, "interest.python", "asks about Python", conv, "p%d" % i, now + 20 + i)
    assert "not learned" in out["note"] and s.live("u1", now + 30) == []
    s.apply("f1", "u1", "forget_memory", {"key": "habit.gym"}, None, now + 40)    # "forget that I go to the gym"
    for i, conv in enumerate("GHI"):
        out = observe(s, "habit.gym", "mentions the gym", conv, "q%d" % i, now + 50 + i)
    assert "not learned" in out["note"]
