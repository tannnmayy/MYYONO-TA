"""The actions the model may propose, their retry class, and the executor that carries them out.

| Tool             | Class      | Why                                                                      |
|------------------|------------|--------------------------------------------------------------------------|
| list_reminders   | read       | changes nothing: safe to retry                                           |
| set_reminder     | idempotent | our own store, with an idempotency key: a retry cannot make a second one |
| update_reminder  | idempotent | same                                                                     |
| cancel_reminder  | idempotent | same                                                                     |
| send_message     | once       | a third-party gateway with no idempotency: every call sends a message    |

Drills (Faults), switched on from the page or the tests, make the failure cases happen on demand: a slow service,
a reply lost *after* the action happened, a service that refuses the next call.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Dict

from google.genai import types

from .coordinator import IDEMPOTENT, ONCE, READ, Transient
from .store import Store

KIND = {"list_reminders": READ, "set_reminder": IDEMPOTENT, "update_reminder": IDEMPOTENT,
        "cancel_reminder": IDEMPOTENT, "send_message": ONCE,
        # memory writes (Task 3), proposed by the memory extractor, not by the chat model
        "remember": IDEMPOTENT, "forget_memory": IDEMPOTENT, "observe": IDEMPOTENT}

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
    types.FunctionDeclaration(
        name="send_message", description="Send a text message to a person. It cannot be unsent.",
        parameters_json_schema={"type": "object", "properties": {
            "to": {"type": "string", "description": "Who receives it, e.g. 'Rahul'."},
            "text": {"type": "string", "description": "The message, as the user wants it sent."}},
            "required": ["to", "text"]}),
]


@dataclass
class Faults:
    delay_s: float = 0.0       # every action takes this long (a slow service)
    lose_reply: int = 0        # the next N actions happen, but their reply never arrives
    refuse: int = 0            # the next N actions are refused before anything happens
    offline: bool = False      # the network is down: the model and embeddings cannot be reached
    drop_stream_after: int = 0 # the next answer's connection drops after N pieces
    repeat_calls: bool = False # the model asks for every action twice (as a buggy model or framework might)
    local_off: bool = False    # the on-device model is treated as not running (Task 4)

    def export(self) -> Dict[str, Any]:
        return {"delay_s": self.delay_s, "lose_reply": self.lose_reply, "refuse": self.refuse,
                "offline": self.offline, "drop_stream_after": self.drop_stream_after,
                "repeat_calls": self.repeat_calls, "local_off": self.local_off}


class Executor:
    def __init__(self, store: Store, session: str, memory=None, llm=None, user: str = "",
                 now=None) -> None:
        self.store, self.session = store, session
        self.memory, self.llm, self.user = memory, llm, user
        self.now = now or __import__("time").time
        self.faults = Faults()
        self.meter = None

    async def run(self, tool: str, args: Dict[str, Any], key: str) -> Dict[str, Any]:
        f = self.faults
        if f.delay_s:
            await asyncio.sleep(f.delay_s)
        if f.refuse > 0:
            f.refuse -= 1
            raise Transient("the service refused the request (drill); nothing happened")
        if tool == "list_reminders":
            result = {"status": "ok", "reminders": await asyncio.to_thread(self.store.reminders, self.session)}
        elif tool in ("remember", "forget_memory", "observe"):
            vec = None
            if tool in ("remember", "observe") and self.llm is not None and not self.faults.offline and not args.get("_private"):
                from .memory import fact_text, norm_key
                try:   # embedded once, when saved; without it the fact is still kept (retrieval falls back)
                    vec = (await self.llm.embed([fact_text(norm_key(args.get("key")), str(args.get("value")))],
                                                "RETRIEVAL_DOCUMENT", meter=self.meter))[0]
                except Exception:
                    vec = None
            result = await asyncio.to_thread(self.memory.apply, key, self.user, tool, args, vec, self.now())
        elif tool == "send_message":
            result = await asyncio.to_thread(self.store.gateway_send, self.session, args.get("to"), args.get("text"))
        elif tool in KIND:
            result = await asyncio.to_thread(self.store.apply, key, self.session, tool, args)
        else:
            return {"status": "error", "error": "unknown tool %s" % tool}
        if f.lose_reply > 0 and result.get("status") == "ok":
            f.lose_reply -= 1
            await asyncio.sleep(3600)      # it happened, but the reply never comes back: the caller times out
        return result
