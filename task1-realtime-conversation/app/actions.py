"""One demo action domain, reminders, to show that an outdated plan never acts.

The rule, from DUET's coordinator (duet_voice/coordinator.py, "epochs"): every reply is planned on the words the
user had said when it started, numbered by the session's epoch. A plan whose epoch is no longer current (the user
has said something since, or pressed Stop) is never carried out. The check and the action happen in one step with
no `await` between them, so in asyncio's single thread nothing can slip in between "still current?" and "done".

Cancelling the reply is the fast path (it usually stops the model before it plans anything); this check is the
guarantee, whatever the timing.

Full action safety (a commit hold, an idempotency ledger, safe retries, concurrent requests) is Task 2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

from google.genai import types

TOOLS = [
    types.FunctionDeclaration(
        name="set_reminder", description="Create a new reminder.",
        parameters_json_schema={"type": "object", "properties": {
            "text": {"type": "string", "description": "What to remind the user of, e.g. 'Call Rahul'."},
            "time": {"type": "string", "description": "24-hour clock time HH:MM, e.g. 19:00 for 7 PM."}},
            "required": ["text", "time"]}),
    types.FunctionDeclaration(
        name="update_reminder", description="Change an existing reminder's time or text. Use this, not "
                                            "set_reminder, when the user changes a reminder that already exists.",
        parameters_json_schema={"type": "object", "properties": {
            "reminder_id": {"type": "integer"},
            "time": {"type": "string", "description": "New 24-hour time HH:MM, if it changes."},
            "text": {"type": "string", "description": "New text, if it changes."}},
            "required": ["reminder_id"]}),
    types.FunctionDeclaration(
        name="cancel_reminder", description="Delete an existing reminder.",
        parameters_json_schema={"type": "object", "properties": {"reminder_id": {"type": "integer"}},
                                "required": ["reminder_id"]}),
    types.FunctionDeclaration(
        name="list_reminders", description="List the user's reminders.",
        parameters_json_schema={"type": "object", "properties": {}}),
]


def clock(value: Any) -> str:
    """'7:00' -> '07:00'; '' if it is not a 24-hour HH:MM time."""
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{2})\s*", str(value or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return ""
    return "%02d:%s" % (int(m.group(1)), m.group(2))


@dataclass
class Reminder:
    id: int
    text: str
    time: str

    def export(self) -> Dict[str, Any]:
        return {"id": self.id, "text": self.text, "time": self.time}


class Reminders:
    def __init__(self) -> None:
        self.items: Dict[int, Reminder] = {}
        self._next = 1
        self.log: List[Dict[str, Any]] = []   # every action carried out, in order

    def export(self) -> List[Dict[str, Any]]:
        return [r.export() for r in self.items.values()]

    def run(self, name: str, args: Dict[str, Any], planned_in: int, current: int) -> Dict[str, Any]:
        """Carry out one tool call planned in epoch `planned_in`, if that is still the current epoch."""
        if planned_in != current:
            return {"status": "not_executed",
                    "reason": "the user said something new after this was planned; it was not carried out"}
        if name == "list_reminders":
            return {"status": "ok", "reminders": self.export()}
        if name == "set_reminder":
            text, time = str(args.get("text") or "").strip(), clock(args.get("time"))
            if not text or not time:
                return {"status": "error", "error": "a reminder needs a text and a 24-hour HH:MM time"}
            r = Reminder(self._next, text, time)
            self._next += 1
            self.items[r.id] = r
            return self._done(name, r, "reminder #%d set: %s at %s" % (r.id, r.text, r.time))
        r = self.items.get(int(args.get("reminder_id") or 0)) if str(args.get("reminder_id") or "").isdigit() \
            else None
        if r is None:
            return {"status": "error", "error": "no reminder with id %s" % args.get("reminder_id"),
                    "reminders": self.export()}
        if name == "cancel_reminder":
            del self.items[r.id]
            return self._done(name, r, "reminder #%d cancelled: %s at %s" % (r.id, r.text, r.time))
        if name == "update_reminder":
            if args.get("time") is not None:
                time = clock(args.get("time"))
                if not time:
                    return {"status": "error", "error": "time must be a 24-hour HH:MM time"}
                r.time = time
            if args.get("text"):
                r.text = str(args["text"]).strip()
            return self._done(name, r, "reminder #%d changed: %s at %s" % (r.id, r.text, r.time))
        return {"status": "error", "error": "unknown tool %s" % name}

    def _done(self, name: str, r: Reminder, note: str) -> Dict[str, Any]:
        self.log.append({"tool": name, "reminder": r.export(), "note": note})
        return {"status": "ok", "reminder": r.export(), "note": note}
