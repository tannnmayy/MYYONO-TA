"""Hybrid routing: which model answers this turn, and checks on everything the small model proposes.

Two models:
  on-device   Qwen3-1.7B on this computer (llama.cpp, any OpenAI-compatible server): ~0.2-0.5 s, free per call,
              works offline, nothing leaves the machine; but small, so it may misread or invent
  cloud       Gemini 3.5 Flash-Lite through Google's API: much more capable; ~1-2 s (once 8 s on the free tier),
              billed per token, needs the network, and the words leave the machine

The decision, in order (`decide`, a pure function, so every rule is testable and every decision explainable):
  1. privacy    Private mode is on, or the message holds sensitive data (a card number, a one-time code,
                a password, an Aadhaar or PAN number, a health condition) -> on-device ONLY, whatever else is true
  2. health     the cloud is unreachable -> on-device (best effort, said so); the on-device model is not running ->
                cloud
  3. complexity explanations, advice, planning, writing, comparisons, several questions, long messages, changes to
                earlier actions, messages to other people -> cloud straight away
  4. otherwise  on-device first; it may hand the turn up itself (ask_cloud)

Then every action the small model proposes is vetted in code BEFORE anything runs (`vet`, from DUET's vet_plan):
the action must be named in the user's words, its time must be the last one they said, and the request must not
be a question or something they dropped. A plan that fails goes to the cloud model: a misreading costs a second,
never a wrong action. Only actions that are cheap to undo (setting or listing reminders) are allowed on-device at
all; changing, cancelling and messaging go to the cloud.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Decision:
    where: str                 # "local" | "cloud" | "none"
    why: str
    private: bool = False      # nothing about this turn may leave the device
    degraded: bool = False     # the cloud would have been better, but it is unreachable

    def export(self) -> Dict[str, Any]:
        return {"where": self.where, "why": self.why, "private": self.private, "degraded": self.degraded}


# -- 1. privacy --------------------------------------------------------------------------------------------
_SENSITIVE = [
    ("a card number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("an Aadhaar number", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("a PAN number", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("a bank code", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("a password or one-time code", re.compile(r"\b(otp|one[- ]time (pass)?code|password|passcode|pin code|cvv|"
                                                r"pin is|pin number)\b", re.I)),
    ("a health matter", re.compile(r"\b(diagnos\w*|prescri\w*|medication|my (blood|sugar|bp) (test|level|report)|"
                                   r"(hiv|cancer|diabetes|depression|anxiety disorder|pregnan\w*|therapy|therapist|"
                                   r"psychiatr\w*))\b", re.I)),
]


def sensitive(text: str) -> str:
    """What kind of sensitive data the message holds ('' if none). It errs towards private: a false alarm costs some
    answer quality, a miss would send private data to a third party."""
    for kind, pattern in _SENSITIVE:
        if pattern.search(text or ""):
            return kind
    return ""


# -- 3. complexity ---------------------------------------------------------------------------------------
_NEEDS_CLOUD = [
    ("asks for an explanation", r"\b(explain|why|how (do|does|did|can|could|would|should|to)|what causes|teach me)\b"),
    ("asks for advice or an opinion", r"\b(should i|advice|advise|recommend|suggest|ideas?|gift|best way|"
                                      r"what'?s a good|what is a good|any good|good (way|stretch|exercise|tip)s?|"
                                      r"is it (worth|safe|good)|"
                                      r"help me (decide|choose|prepare|plan|write|understand))\b"),
    ("asks for writing or planning", r"\b(write|draft|compose|plan|itinerary|summari[sz]e|translate|rewrite|essay|"
                                     r"poem|story|email|letter|code|program|script)\b"),
    ("asks for a comparison or analysis", r"\b(compare|comparison|versus|vs\.?|pros and cons|difference between|"
                                          r"analy[sz]e|evaluate|calculate|estimate)\b"),
    ("needs current information", r"\b(news|latest|today'?s|this week'?s|current(ly)?|price of|stock|weather|"
                                  r"score)\b"),
    ("sends something to another person", r"\b(text|message|whatsapp|email|mail|tell|send)\s+(\w+\s+)?"
                                          r"(that|to say|saying|about)\b|\b(text|message|whatsapp|email) (him|her|"
                                          r"them|my|mom|dad|[a-z]+)\b"),
]
_NEEDS_CLOUD = [(why, re.compile(p, re.I)) for why, p in _NEEDS_CLOUD]
# a change to something that already exists ("cancel my 7 PM reminder", "make it 8"); "remind me to cancel my
# subscription" is a new reminder whose task happens to contain a verb
_CHANGES = re.compile(r"\b(change|move|cancel|delete|remove|update|reschedule|push back)\b.{0,25}\b(reminders?|"
                      r"alarms?|it|that|message)\b|\bmake (it|that)\b", re.I)
_REMINDER_REQUEST = re.compile(r"\b(remind me|set (a |an )?(reminder|alarm)|don'?t let me forget)\b", re.I)
LONG_WORDS = 40
_ABOUT_ME = re.compile(r"\b(my|am i|do i|did i|have i|was i|i am|i'm|where i|what i)\b", re.I)
_ASKS = re.compile(r"\?\s*$|^\W*(what|which|where|when|who|how|any|do|does|is|are|can|could)\b", re.I)


def complexity(text: str) -> str:
    """Why this message needs the cloud model ('' if it does not obviously)."""
    t = text or ""
    if len(t.split()) > LONG_WORDS:
        return "a long message"
    if t.count("?") >= 2:
        return "several questions"
    if _CHANGES.search(t):
        return "changes or cancels an earlier action"
    if _REMINDER_REQUEST.search(t):
        return ""                 # a new reminder: on-device first, whatever verbs its task contains
    if _ABOUT_ME.search(t) and _ASKS.search(t) and not re.search(r"\breminders?\b", t, re.I):
        # measured 2 Dec 2026: asked "Which city am I in right now?" with the answer in its prompt, Qwen3-4B
        # returned a garbled tool call; reasoning over what the assistant remembers is the cloud's job
        return "asks about the user's own details"
    for why, pattern in _NEEDS_CLOUD:
        if pattern.search(t):
            return why
    return ""


def decide(text: str, *, private_mode: bool, local_up: bool, cloud_up: bool) -> Decision:
    kind = sensitive(text)
    if private_mode or kind:
        why = "private: " + (kind and "the message holds %s" % kind or "Private mode is on")
        if not local_up:
            return Decision("none", why + "; the on-device model is not running", private=True)
        return Decision("local", why, private=True)
    need = complexity(text)
    if not cloud_up:
        if not local_up:
            return Decision("none", "neither model can be reached")
        return Decision("local", "the cloud model is unreachable" + ("; on-device best effort (%s)" % need if need
                                                                   else ""), degraded=bool(need))
    if not local_up:
        return Decision("cloud", "the on-device model is not running")
    if need:
        return Decision("cloud", need)
    return Decision("local", "simple: the on-device model first")


# -- the on-device model's instructions and tools ----------------------------------------------------------
# Short on purpose, and without examples. Measured 2 Dec 2026: with a longer prompt full of examples, Qwen3-1.7B
# copied them ("remind me to stretch" -> "Call Rahul at 6 PM") and wrote malformed tool calls; Qwen3-4B with this
# prompt chose the right tool and clean arguments for every reminder, including "6 PM, no wait, 7 PM" -> 19:00.
LOCAL_SYSTEM = """You are the on-device assistant: small, fast and private.
- Greetings, thanks, small talk: reply in one short, friendly sentence.
- A simple fact you are sure of: answer in one short sentence.
- A request for a new reminder: call set_reminder (text = only the task, time = 24-hour HH:MM).
- A question about the user's reminders: call list_reminders.
- Anything else, or if you are unsure: call ask_cloud.
Never say you did something unless you called a tool for it."""

LOCAL_TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "set_reminder", "description": "Create a new reminder.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "Only the task, in the user's words."},
            "time": {"type": "string", "description": "24-hour HH:MM."}},
            "required": ["text", "time"]}}},
    {"type": "function", "function": {
        "name": "list_reminders", "description": "List the user's reminders.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "ask_cloud", "description": "Hand this request to the larger cloud model.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]
LOCAL_ACTIONS = {"set_reminder", "list_reminders"}   # only actions that are cheap to undo run on-device

# Plain small talk gets no tools at all, so a greeting can never become an action. Measured 2 Dec 2026: "hi there!"
# once came back as set_reminder("Call Rahul"), copied from an example in the tool's own description (the check
# refused it; the example is gone too).
_SMALL_TALK = re.compile(r"^\W*(hi|hii+|hello|hey|yo|good (morning|afternoon|evening|night)|thanks?( you)?|thank you|"
                         r"bye|goodbye|see you|talk later|how are you|how'?s it going|ok(ay)?|cool|great|nice|awesome|"
                         r"you'?re (great|awesome|helpful|very helpful))\b", re.I)


def small_talk(text: str) -> bool:
    t = (text or "").strip()
    return bool(_SMALL_TALK.search(t)) and len(t.split()) <= 8 and not _REMINDER_REQUEST.search(t)


# -- vetting the small model's plans ----------------------------------------------------------------------
_HOUR_WORDS = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split())}
_TIME = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?)?(?=\W|$)|\b(%s)(?:\s+(o'?clock))?\b"
                   % "|".join(_HOUR_WORDS), re.I)
_PM = re.compile(r"\b(p\.?\s?m\.?|evening|tonight|night|afternoon)\b", re.I)
_AM = re.compile(r"\b(a\.?\s?m\.?|morning)\b", re.I)
_REMIND = re.compile(r"\b(remind|reminder|don'?t let me forget|alarm)\b", re.I)
_LIST = re.compile(r"\b(what|which|show|list|any|read)\b.*\breminders?\b|\breminders?\b.*\b(do i have|are there)\b",
                   re.I)
_QUESTION = re.compile(r"^\W*(should|shall|is|are|was|were|do|does|did|would it|will it|what if|why|how)\b", re.I)
_POLITE = re.compile(r"^\W*(can|could|would|will)\s+(you|u)\b|^\W*please\b", re.I)
_DROPPED = re.compile(r"\b(never ?mind|forget (it|that|about it)|don'?t (bother|remind)|skip (it|that)|no need)\b", re.I)
_CHANGES_EARLIER = re.compile(r"\b(change|move|update|reschedule|push)\s+(it|that|the|my)\b|\bmake (it|that)\b", re.I)


def _times_said(words: str) -> List[Tuple[int, int, Optional[str]]]:
    """Every time the user said, in order: (hour, minute, 'am'|'pm'|None). Numbers that are not times (a count,
    a date) are ignored when they cannot be an hour."""
    out = []
    for m in _TIME.finditer(words or ""):
        if m.group(1):
            h, mnt = int(m.group(1)), int(m.group(2) or 0)
            half = m.group(3)
            half = "pm" if half and half.lower().startswith("p") else "am" if half else None
        else:
            h, mnt, half = _HOUR_WORDS[m.group(4).lower()], 0, None
        if 0 <= h <= 23 and 0 <= mnt <= 59:
            out.append((h, mnt, half))
    return out


def resolve_time(h: int, mnt: int, half: Optional[str], words: str, now: dt.datetime) -> str:
    """The 24-hour time the user meant: their AM/PM if said, else 'morning'/'evening' words, else the next time this
    clock time comes round (DUET: "a time without AM or PM means the next one")."""
    if h > 12 or h == 0:
        return "%02d:%02d" % (h % 24, mnt)
    if half == "pm" or (half is None and _PM.search(words) and not _AM.search(words)):
        return "%02d:%02d" % (h % 12 + 12, mnt)
    if half == "am" or (half is None and _AM.search(words)):
        return "%02d:%02d" % (h % 12, mnt)
    morning = dt.time(h % 12, mnt)
    return "%02d:%02d" % ((h % 12, mnt) if now.time() < morning else (h % 12 + 12, mnt))


def _plan_time(value: Any) -> Optional[Tuple[int, int]]:
    """The clock time in a plan's time field ("19:00", "7 PM", "08:00 tomorrow")."""
    m = re.search(r"(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?", str(value or ""), re.I)
    if not m:
        return None
    h, mnt = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3) and m.group(3).lower().startswith("p") and h < 12:
        h += 12
    return (h, mnt) if 0 <= h <= 23 and 0 <= mnt <= 59 else None


_FILLER = re.compile(r"^\s*(please\s+)?((can|could|would) you\s+)?(remind me( to)?|set (a |an )?(reminder|alarm)"
                     r"( to| for)?|don'?t let me forget( to)?)\s*", re.I)
_TAIL = re.compile(r",?\s*\b(no,? wait|wait|actually|i mean|sorry|no,)\b.*$", re.I)
_TIME_PHRASE = re.compile(r"\b(at|for|by|around)?\s*\d{1,2}([:.]\d{2})?\s*(a\.?\s?m\.?|p\.?\s?m\.?)?\b|\b(today|tonight|"
                          r"tomorrow|this (morning|evening|afternoon)|in the (morning|evening|afternoon))\b", re.I)
_STOP = {"the", "a", "an", "to", "my", "me", "at", "for", "and", "of", "on", "in", "with", "please"}


def clean_task(text: str) -> str:
    """'Remind me to call Rahul at 6 PM, no wait, 7 PM.' -> 'Call Rahul'."""
    t = _FILLER.sub("", str(text or ""))
    t = _TAIL.sub("", t)
    t = _TIME_PHRASE.sub(" ", t)
    t = re.sub(r"[\s,.;:!?]+$", "", re.sub(r"\s+", " ", t)).strip(" ,.")
    return t[:1].upper() + t[1:] if t else ""


def vet(tool: str, args: Dict[str, Any], words: str, now: dt.datetime) -> Tuple[bool, str, Dict[str, Any]]:
    """(ok, why not, the cleaned arguments). Every rule is about the user's own words, not the model's."""
    w = words or ""
    if tool not in LOCAL_ACTIONS:
        return False, "%s is not allowed on-device" % tool, args
    if _DROPPED.search(w):
        return False, "the user dropped something: the cloud model decides what is left", args
    if tool == "list_reminders":
        if not (_LIST.search(w) or re.search(r"\breminders?\b", w, re.I)):
            return False, "the words do not ask for the reminders", args
        return True, "", {}
    # set_reminder
    if not _REMIND.search(w):
        return False, "the words do not ask for a reminder", args
    if _QUESTION.search(w) and not _POLITE.search(w):
        return False, "a question, not a request", args
    if _CHANGES_EARLIER.search(w) and len(_times_said(w)) <= 1:
        return False, "a change to an earlier reminder: the cloud model knows which", args
    said = _times_said(w)
    if not said:
        return False, "no time in the user's words", args
    planned = _plan_time(args.get("time"))
    if planned is None:
        return False, "the plan has no clock time", args
    h, mnt, half = said[-1]                       # the last time said is the one a correction settled on
    if (planned[0] % 12, planned[1]) != (h % 12, mnt):
        return False, "the plan's time is not the last time the user said", args
    task = clean_task(args.get("text", ""))
    content = [x for x in re.findall(r"[a-z0-9']+", task.lower()) if x not in _STOP]
    if not content or not any(re.search(r"\b%s" % re.escape(x), w, re.I) for x in content):
        task = clean_task(w)                      # the model's text is not from the user's words: take theirs
        content = [x for x in re.findall(r"[a-z0-9']+", task.lower()) if x not in _STOP]
        if not content:
            return False, "no task in the user's words", args
    return True, "", {"text": task, "time": resolve_time(h, mnt, half, w, now)}


# -- what the small model says ----------------------------------------------------------------------------
_CLAIMS = re.compile(r"\b(i'?ve|i have|i'?ll|i will|i just)\s+(set|added|created|scheduled|sent|booked|cancel\w*|"
                     r"changed|updated|reminded)\b|\b(reminders?|alarms?|messages?)\b[^.]{0,40}\b(was|is|has been|"
                     r"have been|been)\s+(set|added|created|scheduled|sent|saved)\b", re.I)


def _words_of(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def echoes(reply: str, user_words: str) -> bool:
    """The reply mostly repeats the user's own message (measured 2 Dec 2026: Qwen3-4B answered "Just got back from the
    gym… what's a good stretch?" with that sentence, word for word)."""
    r, u = _words_of(reply), set(_words_of(user_words))
    function = {"is", "are", "was", "the", "a", "an", "what", "what's", "whats", "it", "it's", "its", "for", "of", "to",
                "and", "i", "you", "your", "my", "me", "do", "does", "one", "line", "please", "s"}
    new = [w for w in r if w not in u and w not in function]   # what the reply adds of its own ("Paris")
    return len(r) >= 6 and not new


def reply_ok(text: str, user_words: str = "") -> str:
    """'' if the on-device model's words may be shown; else why not (then the cloud answers)."""
    t = (text or "").strip()
    if not t:
        return "an empty reply"
    if user_words and echoes(t, user_words):
        return "it repeated the user's message back"
    if len(t.split()) > 80:
        return "a long reply: that is the cloud model's job"
    if _CLAIMS.search(t):
        return "it claims an action it did not take"
    if re.search(r'\{\s*"', t) or re.search(r"\b(ask_cloud|set_reminder|list_reminders)\b", t) or "<tool" in t \
            or "</" in t:
        return "it wrote a tool call as text"
    return ""


def clean_reply(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def spoken(hhmm: str) -> str:
    h, m = (int(x) for x in hhmm.split(":"))
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return ("%d %s" % (h12, suffix)) if m == 0 else ("%d:%02d %s" % (h12, m, suffix))


def confirm(tool: str, outcome: str, result: Any) -> str:
    """The reply after an on-device action, from the action's own result (no second model call; DUET's confirm)."""
    r = result if isinstance(result, dict) else {}
    if tool == "list_reminders":
        items = r.get("reminders") or []
        if not items:
            return "You have no reminders."
        return "Your reminders: " + "; ".join("%s at %s" % (x["text"], spoken(x["time"])) for x in items) + "."
    if outcome == "done":
        rem = r.get("reminder") or {}
        if r.get("existing"):
            return "You already have that one: %s at %s." % (rem.get("text"), spoken(rem.get("time", "00:00")))
        return "Done. I'll remind you: %s at %s." % (rem.get("text"), spoken(rem.get("time", "00:00")))
    if outcome == "not_repeated":
        return "That reminder is already set."
    if outcome == "unknown":
        return "I couldn't confirm that reminder was saved. Please check your reminders; I didn't repeat it."
    return "Sorry, I couldn't set that reminder."


# -- on-device memory retrieval (no network) ---------------------------------------------------------------
def keyword_score(query: str, fact: str) -> float:
    q = {x for x in re.findall(r"[a-z0-9]+", (query or "").lower()) if x not in _STOP and len(x) > 2}
    f = {x for x in re.findall(r"[a-z0-9]+", (fact or "").lower()) if x not in _STOP and len(x) > 2}
    return len(q & f) / len(q) if q else 0.0
