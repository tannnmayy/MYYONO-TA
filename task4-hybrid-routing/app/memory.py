"""Memory across conversations: what is true about the user, kept correct, and found when relevant.

Layers:
  conversation context   this chat's history (app/history.py): gone when the conversation ends
  temporary facts        true for now ("I'm in Delhi this weekend"): stored with an expiry, ignored after it
  persistent facts       true about the user ("I live in Pune", "I'm vegetarian"): kept until changed or forgotten
  observations           short-term: what the assistant NOTICES about how the user operates, without being told
                         (they keep asking about Python, they mention the gym, they keep choosing vegetarian food)

How short-term becomes long-term (consolidation):
  * A stated fact ("I'm vegetarian") is strong evidence: it goes straight to long-term memory.
  * A noticed pattern is weak evidence: it starts as an observation, counted once per conversation.
  * Seen in PROMOTE_AFTER (3) separate conversations within EVIDENCE_WINDOW_DAYS (30) -> promoted to a
    persistent memory ("noticed in 3 conversations"), retrievable like any other fact.
  * If it matches something already in long-term memory (same key), it does not duplicate it: it reinforces it
    (confirmed +1, last_confirmed = now).
  * Evidence older than the window is dropped: a one-off interest fades instead of becoming identity.
  * If the user deletes or asks to forget it, it is dismissed and never learned again from observation.

Two separate jobs, two separate mechanisms:
  * "What is TRUE?" is the store's job. Facts are named slots (key -> value). A correction writes the same key:
    the old row is kept but marked superseded, and a partial unique index makes two live values for one key
    impossible. So a correction can never leave the old value retrievable.
  * "What is RELEVANT?" is retrieval's job. Every fact is embedded when it is saved; each message is embedded
    once and the closest facts go into the prompt, plus the user's core identity and every active temporary
    fact (few, and about now). If embeddings are unavailable, retrieval falls back to those plus the most recent
    facts: a weaker answer, never no answer.

Writing: after a reply, a background extractor (one model call, JSON) reads the exchanges since the last successful
extraction and proposes operations: set, forget, or confirm (a contradiction that is not an explicit correction:
asked about, never overwritten silently). The writes go through the Task 2 coordinator as actions, so they
inherit its guarantees: written once (idempotency keys), never from words the user has since changed (epochs).
"""

from __future__ import annotations

import array
import asyncio
import datetime as dt
import json
import logging
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("task3.memory")

CORE_KEYS = {"name", "home_city"}            # always in the prompt, whatever the question
TOP_K = 8
MIN_SCORE = 0.45                             # cosine similarity (gemini-embedding-001, 768 dims)
DEFAULT_TEMPORARY_H = 24.0                   # a temporary fact with no clear end lasts a day
MAX_TEMPORARY_DAYS = 30.0
PROMOTE_AFTER = 3                            # separate conversations before a noticed pattern becomes long-term
EVIDENCE_WINDOW_DAYS = 30.0                  # older sightings no longer count

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('persistent', 'temporary')), expires_at REAL,
    active INTEGER NOT NULL DEFAULT 1, superseded_by INTEGER, source TEXT, created REAL NOT NULL,
    ended REAL, embedding BLOB, confirmed INTEGER NOT NULL DEFAULT 1, last_confirmed REAL);
CREATE UNIQUE INDEX IF NOT EXISTS one_live_value ON memories(user, key) WHERE active = 1;
CREATE TABLE IF NOT EXISTS memory_ops (key TEXT PRIMARY KEY, user TEXT NOT NULL, result TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    conversations TEXT NOT NULL DEFAULT '[]', first_seen REAL NOT NULL, last_seen REAL NOT NULL,
    promoted_to INTEGER);
CREATE UNIQUE INDEX IF NOT EXISTS one_observation ON observations(user, key);
"""


def norm_key(key: str) -> str:
    """'Sister Birthday' -> 'sister_birthday'; dots kept ('sister.birthday')."""
    k = re.sub(r"[^a-z0-9._]+", "_", str(key or "").strip().lower()).strip("_.")
    return k[:64]


def _same(a: str, b: str) -> bool:
    return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def fact_text(key: str, value: str) -> str:
    return "%s: %s" % (key.replace(".", " ").replace("_", " "), value)


def _pack(vec: Optional[List[float]]) -> Optional[bytes]:
    return array.array("f", vec).tobytes() if vec else None


def _unpack(blob: Optional[bytes]) -> Optional[List[float]]:
    if not blob:
        return None
    a = array.array("f")
    a.frombytes(blob)
    return list(a)


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conn().executescript(SCHEMA)
        for column in ("confirmed INTEGER NOT NULL DEFAULT 1", "last_confirmed REAL"):   # databases made earlier
            try:
                self._conn().execute("ALTER TABLE memories ADD COLUMN " + column)
            except sqlite3.OperationalError:
                pass

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    # -- writes: once per idempotency key --------------------------------------------------------
    def apply(self, op_key: str, user: str, tool: str, args: Dict[str, Any], vec: Optional[List[float]],
              now: float) -> Dict[str, Any]:
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            row = c.execute("SELECT result FROM memory_ops WHERE key = ?", (op_key,)).fetchone()
            if row is not None:
                c.execute("COMMIT")
                return {**json.loads(row["result"]), "deduplicated": True}
            if tool == "remember":
                result = self._set(c, user, args, vec, now)
            elif tool == "forget_memory":
                result = self._forget(c, user, norm_key(args.get("key")), now)
            elif tool == "observe":
                result = self._observe(c, user, args, vec, now)
            else:
                result = {"status": "error", "error": "unknown memory operation %s" % tool}
            if result.get("status") == "ok":
                c.execute("INSERT INTO memory_ops (key, user, result, at) VALUES (?, ?, ?, ?)",
                          (op_key, user, json.dumps(result), now))
            c.execute("COMMIT")
            return result
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def _set(self, c: sqlite3.Connection, user: str, args: Dict[str, Any], vec, now: float) -> Dict[str, Any]:
        key, value = norm_key(args.get("key")), str(args.get("value") or "").strip()
        kind = args.get("kind") if args.get("kind") in ("persistent", "temporary") else "temporary"
        expires = args.get("expires_at") if kind == "temporary" else None
        if not key or not value:
            return {"status": "error", "error": "a memory needs a key and a value"}
        old = c.execute("SELECT * FROM memories WHERE user = ? AND key = ? AND active = 1", (user, key)).fetchone()
        if old is not None and _same(old["value"], value) and old["kind"] == kind:
            if kind == "temporary":
                c.execute("UPDATE memories SET expires_at = ? WHERE id = ?", (expires, old["id"]))
            return {"status": "ok", "memory": self._out(old), "note": "memory unchanged: %s = %s" % (key, value)}
        if old is not None:   # a correction: the old value stays on record, but is no longer true
            c.execute("UPDATE memories SET active = 0, ended = ? WHERE id = ?", (now, old["id"]))
        cur = c.execute("INSERT INTO memories (user, key, value, kind, expires_at, source, created, embedding) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (user, key, value, kind, expires, str(args.get("source") or "")[:300], now, _pack(vec)))
        if old is not None:
            c.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (cur.lastrowid, old["id"]))
        new = c.execute("SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)).fetchone()
        if old is not None:
            note = "memory corrected: %s was '%s', now '%s'" % (key, old["value"], value)
        else:
            note = "memory saved: %s = %s (%s)" % (key, value, kind)
        return {"status": "ok", "memory": self._out(new), "previous": old["value"] if old else None, "note": note}

    def _forget(self, c: sqlite3.Connection, user: str, key: str, now: float) -> Dict[str, Any]:
        # forgotten on purpose: never learned again from observation, even if nothing had been noticed yet
        c.execute("INSERT INTO observations (user, key, value, conversations, first_seen, last_seen, promoted_to) "
                  "VALUES (?, ?, '(forgotten)', '[]', ?, ?, -1) ON CONFLICT(user, key) DO UPDATE SET promoted_to = -1",
                  (user, key, now, now))
        old = c.execute("SELECT * FROM memories WHERE user = ? AND key = ? AND active = 1", (user, key)).fetchone()
        if old is None:
            return {"status": "ok", "note": "nothing stored under %s" % key}
        c.execute("UPDATE memories SET active = 0, ended = ? WHERE id = ?", (now, old["id"]))
        return {"status": "ok", "memory": self._out(old), "note": "memory forgotten: %s (was '%s')" % (key, old["value"])}

    def _observe(self, c: sqlite3.Connection, user: str, args: Dict[str, Any], vec, now: float) -> Dict[str, Any]:
        """A pattern noticed in one conversation: count it, and promote or reinforce when the evidence is there."""
        key, value = norm_key(args.get("key")), str(args.get("value") or "").strip()
        # the extractor sometimes copies the counter it was shown into the value ("... (3 of 4 conversations)")
        value = re.sub(r"\s*[\(\[][^\)\]]*\bconversations?\b[^\)\]]*[\)\]]\s*$", "", value).strip()
        conversation = str(args.get("conversation") or "")
        if not key or not value:
            return {"status": "error", "error": "an observation needs a key and a value"}
        row = c.execute("SELECT * FROM observations WHERE user = ? AND key = ?", (user, key)).fetchone()
        if row is not None and row["promoted_to"] == -1:
            return {"status": "ok", "note": "not learned: the user asked to forget %s" % key}
        seen = json.loads(row["conversations"]) if row is not None else []
        if row is not None and now - row["last_seen"] > EVIDENCE_WINDOW_DAYS * 86400:
            seen = []                                  # old evidence no longer counts: it starts again
        if conversation and conversation not in seen:
            seen.append(conversation)
        if row is None:
            c.execute("INSERT INTO observations (user, key, value, conversations, first_seen, last_seen) "
                      "VALUES (?, ?, ?, ?, ?, ?)", (user, key, value, json.dumps(seen), now, now))
        else:
            c.execute("UPDATE observations SET value = ?, conversations = ?, last_seen = ? WHERE id = ?",
                      (value, json.dumps(seen), now, row["id"]))
        live = c.execute("SELECT * FROM memories WHERE user = ? AND key = ? AND active = 1", (user, key)).fetchone()
        if live is not None:                           # it matches long-term memory: reinforce, don't duplicate
            c.execute("UPDATE memories SET confirmed = confirmed + 1, last_confirmed = ? WHERE id = ?", (now, live["id"]))
            mem = c.execute("SELECT * FROM memories WHERE id = ?", (live["id"],)).fetchone()
            return {"status": "ok", "memory": self._out(mem), "reinforced": True,
                    "note": "seen again: %s (confirmed %d times)" % (key, mem["confirmed"])}
        if len(seen) >= PROMOTE_AFTER:                 # enough separate conversations: long-term now
            cur = c.execute("INSERT INTO memories (user, key, value, kind, source, created, embedding, confirmed, "
                            "last_confirmed) VALUES (?, ?, ?, 'persistent', ?, ?, ?, ?, ?)",
                            (user, key, value, "noticed in %d conversations" % len(seen), now, _pack(vec),
                             len(seen), now))
            c.execute("UPDATE observations SET promoted_to = ? WHERE user = ? AND key = ?", (cur.lastrowid, user, key))
            mem = c.execute("SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)).fetchone()
            return {"status": "ok", "memory": self._out(mem), "promoted": True,
                    "note": "learned: %s = %s (noticed in %d separate conversations)" % (key, value, len(seen))}
        return {"status": "ok", "observed": len(seen),
                "note": "noticed: %s (%d of %d conversations)" % (key, len(seen), PROMOTE_AFTER)}

    def delete(self, user: str, mem_id: int, now: float) -> bool:
        """The user's own delete button. A deleted habit is never learned again from observation."""
        self._conn().execute("UPDATE observations SET promoted_to = -1 WHERE user = ? AND key = (SELECT key FROM "
                             "memories WHERE id = ? AND user = ?)", (user, int(mem_id), user))
        cur = self._conn().execute("UPDATE memories SET active = 0, ended = ? WHERE id = ? AND user = ? AND active = 1",
                                   (now, int(mem_id), user))
        return cur.rowcount > 0

    # -- reads ---------------------------------------------------------------------------------
    @staticmethod
    def _out(r: sqlite3.Row) -> Dict[str, Any]:
        return {"id": r["id"], "key": r["key"], "value": r["value"], "kind": r["kind"], "expires_at": r["expires_at"],
                "created": r["created"], "active": bool(r["active"]), "superseded_by": r["superseded_by"],
                "source": r["source"], "confirmed": r["confirmed"], "last_confirmed": r["last_confirmed"]}

    def live(self, user: str, now: float) -> List[Tuple[Dict[str, Any], Optional[List[float]]]]:
        """Facts true now: active, and not expired."""
        rows = self._conn().execute(
            "SELECT * FROM memories WHERE user = ? AND active = 1 AND (expires_at IS NULL OR expires_at > ?) "
            "ORDER BY created DESC", (user, now)).fetchall()
        return [(self._out(r), _unpack(r["embedding"])) for r in rows]

    def observations(self, user: str, now: float) -> List[Dict[str, Any]]:
        """Patterns being noticed and not yet long-term (within the evidence window, not dismissed)."""
        rows = self._conn().execute(
            "SELECT * FROM observations WHERE user = ? AND promoted_to IS NULL AND last_seen > ? ORDER BY last_seen DESC",
            (user, now - EVIDENCE_WINDOW_DAYS * 86400)).fetchall()
        return [{"key": r["key"], "value": r["value"], "seen": len(json.loads(r["conversations"])),
                 "needed": PROMOTE_AFTER} for r in rows]

    def everything(self, user: str) -> List[Dict[str, Any]]:
        """Every row, superseded and forgotten ones included (tests and the audit trail)."""
        return [self._out(r) for r in self._conn().execute(
            "SELECT * FROM memories WHERE user = ? ORDER BY id", (user,))]


def describe(m: Dict[str, Any], now: float) -> str:
    """One line for the prompt: the fact, its tier, and how old it is."""
    age_days = (now - m["created"]) / 86400
    said = "noted today" if age_days < 1 else "noted %d day%s ago" % (int(age_days), "" if int(age_days) == 1 else "s")
    if str(m.get("source") or "").startswith("noticed in"):
        return "- %s: %s (a pattern noticed in %d conversations, not stated by the user)" % (
            m["key"], m["value"], int(m.get("confirmed") or 0))
    if m["kind"] == "temporary" and m.get("expires_at"):
        until = dt.datetime.fromtimestamp(m["expires_at"]).strftime("%a %d %b %H:%M")
        return "- %s: %s (temporary, until %s; %s)" % (m["key"], m["value"], until, said)
    return "- %s: %s (%s)" % (m["key"], m["value"], said)


async def retrieve(store: MemoryStore, llm, user: str, query: str, now: float, faults: Any = None,
                   on_device: bool = False, meter: Any = None) -> Tuple[List[Tuple[Dict[str, Any], Optional[float], str]], str]:
    """The facts to put in the prompt for this message: [(fact, score, why)], and the mode used."""
    live = await asyncio.to_thread(store.live, user, now)
    if not live:
        return [], "no memories"
    chosen: Dict[int, Tuple[Dict[str, Any], Optional[float], str]] = {}
    for m, _ in live:
        if m["key"] in CORE_KEYS:
            chosen[m["id"]] = (m, None, "core")
        elif m["kind"] == "temporary":
            chosen[m["id"]] = (m, None, "temporary")
    if on_device:
        # an on-device turn stays on the device: keywords instead of the cloud's embeddings (Task 4)
        from .router import keyword_score
        scored = sorted(((keyword_score(query, fact_text(m["key"], m["value"])), m) for m, _ in live),
                        key=lambda x: -x[0])
        for score, m in scored[:TOP_K]:
            if score > 0:
                prev = chosen.get(m["id"])
                chosen[m["id"]] = (m, round(score, 3), prev[2] + "+keywords" if prev else "keywords")
        return sorted(chosen.values(), key=lambda x: -(x[1] if x[1] is not None else 2.0)), "on-device (keywords)"
    try:
        q = (await llm.embed([query], "RETRIEVAL_QUERY", timeout_s=3.0, faults=faults, meter=meter))[0]
    except Exception as exc:     # no embeddings: core + temporary + the most recent facts
        log.warning("retrieval fallback: %s", exc)
        for m, _ in live[:TOP_K]:
            chosen.setdefault(m["id"], (m, None, "recent (fallback)"))
        return list(chosen.values()), "fallback: embeddings unavailable"
    scored = sorted(((cosine(q, v), m) for m, v in live if v), key=lambda x: -x[0])
    for score, m in scored[:TOP_K]:
        if score >= MIN_SCORE:
            prev = chosen.get(m["id"])
            chosen[m["id"]] = (m, round(score, 3), prev[2] + "+relevant" if prev else "relevant")
    for m, v in live:
        if v is None:
            chosen.setdefault(m["id"], (m, None, "no vector"))
    ranked = sorted(chosen.values(), key=lambda x: -(x[1] if x[1] is not None else 2.0))
    return ranked, "embeddings"


# -- the extractor ---------------------------------------------------------------------------------
EXTRACT_SYSTEM = """\
You maintain a memory of facts about one user, for an assistant that talks with them across many conversations. \
You read the newest part of a conversation and say what to change in the memory. You never chat."""

EXTRACT_PROMPT = """\
Now: {now}

The memory now (key: value):
{memories}

Patterns noticed so far, not yet in the memory (key: what was noticed):
{observations}

Earlier in the conversation (context only):
{context}

NEW since the last update (decide only from these):
{new}

Return JSON: {{"operations": [ ... ]}}, possibly empty. Each operation is one of:
  {{"op": "set", "key": "...", "value": "...", "kind": "persistent" | "temporary", "expires": "YYYY-MM-DDTHH:MM" or null, "evidence": "the user's words"}}
  {{"op": "forget", "key": "...", "evidence": "..."}}
  {{"op": "confirm", "key": "...", "stored": "...", "heard": "...", "question": "one short question to ask the user"}}
  {{"op": "observe", "key": "...", "value": "...", "evidence": "the user's words"}}

Rules:
- Only facts the USER states about themselves or the people and things in their life. Never the assistant's \
suggestions, never questions, hypotheticals or examples.
- persistent: stable facts (name, where they live, job, employer, manager, diet, allergies, family members and \
their details, lasting preferences). temporary: true for now only (where they are this week, an illness, a mood, \
a current plan or trip); give "expires" for when it stops being true (end of the weekend, tomorrow night...). If \
unsure, temporary.
- Keys are short and lowercase: name, home_city, current_location, job, employer, manager, diet, allergies, \
sister.name, sister.birthday, mother.name, preference.music ... REUSE the existing key when the fact is about the \
same thing.
- Values are plain words, the way the user would say them: dates as "21 March" (never numbers like 21-03 or 03-21, which can be read two ways), times as "7 PM", places and names spelled out.
- Within the new words, a later statement replaces an earlier one ("Arjun, no wait, Karan" -> only Karan).
- An explicit correction of a stored fact ("actually", "sorry, it's", "not X but Y", "I moved to") -> set the \
same key to the new value.
- Something that contradicts a stored fact WITHOUT saying it is a correction (stored diet vegetarian, user says \
they ate chicken) -> confirm. Do not set.
- The user asks to forget something, or says it is no longer true -> forget.
- observe: something the user's messages SHOW about how they operate without stating it as a fact about \
themselves, that would help in later conversations: a subject they ask about (Python, cooking, cricket), an \
activity they mention doing (the gym, running), a kind of choice they make (vegetarian dishes). Keys: \
interest.<subject>, habit.<activity>, preference.<kind>; value: a short phrase ("asks about Python programming"). \
One per subject. Not for one-off errands (a reminder to buy milk), small talk, or anything stated outright: \
"I go to the gym every morning" is STATED (set habit.gym, persistent); "just got back from the gym" is SHOWN (observe).
- REUSE the key of a noticed pattern or a memory when it is about the same thing.
- Nothing new about the user -> {{"operations": []}}."""


_STATED = re.compile(r"\bi(?:'m| am)?\s+(?:always|usually|often|never|regularly)\b|\bi\s+(?:go|do|eat|play|run|swim|"
                     r"train|work out|cook|love|like|prefer|hate|avoid)\b.*|\bevery (?:day|morning|evening|night|week|"
                     r"weekend)\b", re.I)


def stated(evidence: str) -> bool:
    """The user SAID it about themselves ("I go to the gym every morning"), rather than it showing ("just got back from
    the gym"): then it is a fact for long-term memory at once, not an observation that needs repeating. Measured
    2 Dec 2026: the extractor sometimes filed a stated habit as an observation."""
    return bool(_STATED.search(evidence or ""))


def parse_ops(text: str) -> List[Dict[str, Any]]:
    try:
        data = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return []
    ops = data.get("operations") if isinstance(data, dict) else data
    return [o for o in (ops or []) if isinstance(o, dict) and o.get("op") in ("set", "forget", "confirm", "observe")
            and o.get("key")]


def expiry(op: Dict[str, Any], now: float) -> Optional[float]:
    """A temporary fact's end as a timestamp: as given (within 30 days), else a day from now. None: already over."""
    try:
        at = dt.datetime.fromisoformat(str(op.get("expires") or "").strip()).timestamp()
    except ValueError:
        at = now + DEFAULT_TEMPORARY_H * 3600
    if at <= now:
        return None
    return min(at, now + MAX_TEMPORARY_DAYS * 86400)
