"""Where actions really happen: a SQLite database, and a simulated message gateway.

The idempotency guarantee lives here, not in memory: every state-changing action arrives with an idempotency key,
and the `actions` table has that key as its PRIMARY KEY. The check ("seen this key?") and the write happen in one
transaction (BEGIN IMMEDIATE takes the write lock first), so two copies of the same action, from a retry, a second
tab or a parallel request, cannot both run, even across a server restart.

The message gateway stands for a third-party service with no idempotency support (most SMS and chat APIs): every
call sends a message. That is why the coordinator never retries it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, text TEXT NOT NULL, time TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS actions (
    key TEXT PRIMARY KEY, session TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL, result TEXT NOT NULL,
    at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, recipient TEXT NOT NULL, text TEXT NOT NULL,
    at REAL NOT NULL);
"""


def clock(value: Any) -> str:
    """'7:00' -> '07:00'; '' if it is not a 24-hour HH:MM time."""
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{2})\s*", str(value or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return ""
    return "%02d:%s" % (int(m.group(1)), m.group(2))


def _same(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:   # one connection per thread (SQLite connections are not shared across threads)
            conn = sqlite3.connect(self.path, timeout=10, isolation_level=None, check_same_thread=True)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    # -- state-changing, exactly once per idempotency key -------------------------------------------
    def apply(self, key: str, session: str, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            row = c.execute("SELECT result FROM actions WHERE key = ?", (key,)).fetchone()
            if row is not None:            # this exact action already happened: its result, nothing done again
                c.execute("COMMIT")
                return {**json.loads(row["result"]), "deduplicated": True}
            result = self._do(c, session, tool, args)
            if result.get("status") == "ok":
                c.execute("INSERT INTO actions (key, session, tool, args, result, at) VALUES (?, ?, ?, ?, ?, ?)",
                          (key, session, tool, json.dumps(args, sort_keys=True), json.dumps(result), time.time()))
            c.execute("COMMIT")
            return result
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def _do(self, c: sqlite3.Connection, session: str, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        if tool == "set_reminder":
            text, at = str(args.get("text") or "").strip(), clock(args.get("time"))
            if not text or not at:
                return {"status": "error", "error": "a reminder needs a text and a 24-hour HH:MM time"}
            for r in c.execute("SELECT * FROM reminders WHERE session = ? AND active = 1 AND time = ?", (session, at)):
                if _same(r["text"], text):   # the same reminder already exists: not a second one
                    return {"status": "ok", "reminder": self._out(r), "note": "already exists: reminder #%d, %s at %s"
                            % (r["id"], r["text"], r["time"]), "existing": True}
            cur = c.execute("INSERT INTO reminders (session, text, time, created, updated) VALUES (?, ?, ?, ?, ?)",
                            (session, text, at, now, now))
            r = c.execute("SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)).fetchone()
            return {"status": "ok", "reminder": self._out(r), "note": "reminder #%d set: %s at %s" % (r["id"], text, at)}
        rid = args.get("reminder_id")
        r = c.execute("SELECT * FROM reminders WHERE id = ? AND session = ? AND active = 1",
                      (int(rid) if str(rid).isdigit() else -1, session)).fetchone()
        if r is None:
            return {"status": "error", "error": "no active reminder with id %s" % rid,
                    "reminders": [self._out(x) for x in c.execute(
                        "SELECT * FROM reminders WHERE session = ? AND active = 1", (session,))]}
        if tool == "cancel_reminder":
            c.execute("UPDATE reminders SET active = 0, updated = ? WHERE id = ?", (now, r["id"]))
            return {"status": "ok", "reminder": self._out(r), "note": "reminder #%d cancelled: %s at %s"
                    % (r["id"], r["text"], r["time"])}
        if tool == "update_reminder":
            text, at = r["text"], r["time"]
            if args.get("time") is not None:
                at = clock(args.get("time"))
                if not at:
                    return {"status": "error", "error": "time must be a 24-hour HH:MM time"}
            if args.get("text"):
                text = str(args["text"]).strip()
            c.execute("UPDATE reminders SET text = ?, time = ?, updated = ? WHERE id = ?", (text, at, now, r["id"]))
            r = c.execute("SELECT * FROM reminders WHERE id = ?", (r["id"],)).fetchone()
            return {"status": "ok", "reminder": self._out(r), "note": "reminder #%d changed: %s at %s"
                    % (r["id"], text, at)}
        return {"status": "error", "error": "unknown tool %s" % tool}

    @staticmethod
    def _out(r: sqlite3.Row) -> Dict[str, Any]:
        return {"id": r["id"], "text": r["text"], "time": r["time"]}

    # -- reads --------------------------------------------------------------------------------------
    def reminders(self, session: str) -> List[Dict[str, Any]]:
        return [self._out(r) for r in self._conn().execute(
            "SELECT * FROM reminders WHERE session = ? AND active = 1 ORDER BY time, id", (session,))]

    def outbox(self, session: str) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._conn().execute(
            "SELECT id, recipient, text FROM outbox WHERE session = ? ORDER BY id", (session,))]

    def actions(self, session: str) -> List[Dict[str, Any]]:
        return [{"key": r["key"], "tool": r["tool"], "args": json.loads(r["args"])} for r in self._conn().execute(
            "SELECT * FROM actions WHERE session = ? ORDER BY at", (session,))]

    # -- the third-party gateway: no idempotency, every call sends ----------------------------------
    def gateway_send(self, session: str, recipient: str, text: str) -> Dict[str, Any]:
        recipient, text = str(recipient or "").strip(), str(text or "").strip()
        if not recipient or not text:
            return {"status": "error", "error": "a message needs a recipient and a text"}
        cur = self._conn().execute("INSERT INTO outbox (session, recipient, text, at) VALUES (?, ?, ?, ?)",
                                   (session, recipient, text, time.time()))
        return {"status": "ok", "message_id": cur.lastrowid, "note": "message sent to %s: %s" % (recipient, text)}
