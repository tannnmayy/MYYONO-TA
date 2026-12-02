"""One conversation's history: what the user actually saw (or heard), bounded, with a running summary.

Rules:
- A user message that arrives before any reply reached the user joins the open user turn: a correction is
  always read next to what it corrects ("Remind me at 6 PM." + "Actually, make that 7 PM.").
- An assistant turn holds only what reached the user. A reply cut off part-way keeps the part that was shown
  (or heard), marked so the model knows where it stopped. A reply the user never saw is not stored at all.
- The model gets the recent turns word for word, up to `budget_tokens`; older turns are folded into a running
  summary (by the session, in the background, after a reply). The newest `keep_recent` turns are never folded.

Provider-neutral: plain (role, text) pairs. The model's native turns (function calls, thought signatures)
live only inside one reply's tool loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MARKERS = {
    "complete": "",
    "cut_off": " [the user interrupted here]",
    "stopped": " [the user stopped this reply here]",
    "failed": " [the connection dropped here]",
}


def estimate_tokens(text: str) -> int:
    """About four characters a token for English. A guard, not a bill: exact counting would cost an API call."""
    return len(text) // 4 + 1


@dataclass
class Turn:
    id: int
    role: str                       # "user" | "assistant"
    text: str
    status: str = "complete"        # assistant turns: complete | cut_off | stopped | failed
    notes: List[str] = field(default_factory=list)   # actions carried out in this reply
    reply: Optional[int] = None     # the reply (turn number) an assistant turn came from
    private: bool = False           # handled on-device only: never sent to the cloud, now or later

    def rendered(self, redact: bool = False) -> str:
        if redact and self.private:
            return ("[a private message, kept on the user's device]" if self.role == "user"
                    else "[a private reply, kept on the device]")
        if self.role == "user":
            return self.text
        if self.text.strip():
            text = self.text + MARKERS.get(self.status, "")
        else:   # stopped before any words were shown, or a reply that was only actions
            text = "(stopped before any of it was shown)" if self.status == "stopped" else ""
        if self.notes:
            text += ("\n" if text else "") + "\n".join("(%s)" % n for n in self.notes)
        return text or "(no words)"

    def export(self) -> Dict:
        return {"id": self.id, "role": self.role, "text": self.text, "status": self.status,
                "notes": list(self.notes), "reply": self.reply, "private": self.private}


class History:
    def __init__(self, budget_tokens: int = 4000, keep_recent: int = 4) -> None:
        self.turns: List[Turn] = []
        self.summary = ""
        self.budget_tokens = budget_tokens
        self.keep_recent = max(2, keep_recent)
        self._next_id = 1

    def _new(self, **kw) -> Turn:
        turn = Turn(id=self._next_id, **kw)
        self._next_id += 1
        self.turns.append(turn)
        return turn

    # -- recording ------------------------------------------------------------------------------
    def add_user(self, text: str) -> Tuple[Turn, bool]:
        """(the user turn, whether the text joined an open turn that no reply had reached yet)."""
        if self.turns and self.turns[-1].role == "user":
            self.turns[-1].text += "\n" + text
            return self.turns[-1], True
        return self._new(role="user", text=text), False

    def mark_private(self) -> None:
        """The open request is private: it, and the reply it gets, never go to the cloud."""
        if self.turns and self.turns[-1].role == "user":
            self.turns[-1].private = True

    def add_assistant(self, text: str, status: str = "complete", notes: Optional[List[str]] = None,
                      reply: Optional[int] = None, private: bool = False) -> Turn:
        return self._new(role="assistant", text=text, status=status, notes=list(notes or []), reply=reply,
                         private=private)

    def cut_heard(self, reply: int, heard: int) -> Optional[Turn]:
        """Voice: the user talked over a reply that had already been written down in full, after hearing its
        first `heard` characters. Keep only those, marked as cut off."""
        for turn in reversed(self.turns):
            if turn.role == "assistant" and turn.reply == reply:
                if 0 <= heard < len(turn.text):
                    turn.text = turn.text[:heard].rstrip()
                    turn.status = "cut_off"
                return turn
        return None

    def open_request(self) -> str:
        """What the user has said that no reply has reached yet ('' if the last word was the assistant's)."""
        return self.turns[-1].text if self.turns and self.turns[-1].role == "user" else ""

    # -- what the model sees --------------------------------------------------------------------
    def messages(self, redact: bool = False) -> List[Tuple[str, str]]:
        """The conversation for a model. redact=True for the cloud: private turns become placeholders."""
        return [(t.role, t.rendered(redact)) for t in self.turns]

    def tokens(self) -> int:
        return estimate_tokens(self.summary) + sum(estimate_tokens(t.rendered()) for t in self.turns)

    def foldable(self) -> List[Turn]:
        """The oldest turns to fold into the summary so that the rest fits the budget: whole exchanges only
        (what is left starts with a user turn), never the newest `keep_recent` turns."""
        if self.tokens() <= self.budget_tokens:
            return []
        limit = len(self.turns) - self.keep_recent
        total = self.tokens()
        cut = 0
        for i in range(limit):
            total -= estimate_tokens(self.turns[i].rendered())
            if self.turns[i].role == "assistant" and (i + 1 >= len(self.turns) or self.turns[i + 1].role == "user"):
                cut = i + 1
                if total <= self.budget_tokens:
                    break
        return self.turns[:cut]

    def fold(self, ids: List[int], summary: str) -> None:
        """Replace the folded turns by the new summary (or just drop them if summarising failed)."""
        gone = set(ids)
        self.turns = [t for t in self.turns if t.id not in gone]
        self.summary = summary

    def export(self) -> Dict:
        return {"summary": self.summary, "turns": [t.export() for t in self.turns], "tokens": self.tokens(),
                "budget_tokens": self.budget_tokens}
