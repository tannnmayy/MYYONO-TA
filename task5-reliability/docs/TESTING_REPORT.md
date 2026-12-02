# Testing report: system reliability and evaluation

The prototype (Tasks 1–3 together: an interruptible streaming chat with voice, safe actions, and memory) tested
against the six situations the assignment names. Each was run several times on the real Gemini API, and each
result was checked against what the server actually stored, not only what the assistant said.

- [1. How it was tested](#1-how-it-was-tested)
- [2. The six situations: observed behaviour](#2-the-six-situations-observed-behaviour)
- [3. Failures found, and the fixes](#3-failures-found-and-the-fixes)
- [4. What is still weak, and the next improvements](#4-what-is-still-weak-and-the-next-improvements)
- [5. Reproduce](#5-reproduce)

## 1. How it was tested

| Layer | What | How |
|---|---|---|
| Rules | The coordinator (gate, epochs, typing pause, ledger, retry classes, shielding, one writer), the action store (idempotency keys under 20 threads), the memory store (one live value per key, expiry, forget, users kept apart), retrieval ranking | `pytest tests/test_coordinator.py tests/test_memory_rules.py`. No model; deterministic |
| Live behaviour | Task 1 (7 tests), Task 2 (9), Task 3 (6) | `pytest tests`. A real server, real Gemini, the browser's WebSocket protocol |
| **The six situations** | 23 cases, 50 checks, each case run 3 times | `python -m eval.run_scenarios --runs 3` (results in `results/`) |
| The browser | The page itself: the chat, the action timeline, the memory panel, the drills | Driven by hand, in the in-app browser |

**Failures on demand.** Real failures are rare when you want to observe them, so the prototype has **drills**,
switchable from the page or from a test:
- the network off (model and embeddings unreachable);
- an answer's connection dropping part-way;
- a reply lost *after* its action happened;
- a service refusing once;
- a slow service;
- the model asking for every action twice;
- time travel (7 days later).

## 2. The six situations: observed behaviour

Result columns: **case runs passed** over 3 runs each.

| Situation | Case | Passed | Failed checks |
|---|---|---|---|
| 1. The user interrupts an ongoing AI response | Stop pressed mid-answer | 3 / 3 |  |
| 1. The user interrupts an ongoing AI response | A new message mid-answer | 3 / 3 |  |
| 1. The user interrupts an ongoing AI response | Talking over the voice | 3 / 3 |  |
| 2. The user changes an instruction during execution | 6 PM -> 7 PM while the action waits | 3 / 3 |  |
| 2. The user changes an instruction during execution | 6 PM -> 7 PM after it ran | 3 / 3 |  |
| 2. The user changes an instruction during execution | 6 PM -> 7 PM before any plan | 3 / 3 |  |
| 3. Multiple requests arrive simultaneously | 5 conversations at once | 3 / 3 |  |
| 3. Multiple requests arrive simultaneously | A double send | 3 / 3 |  |
| 3. Multiple requests arrive simultaneously | Two requests 0.1 s apart | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Model unreachable, then back | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Answer stream drops part-way | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Reminder done, reply lost | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Message sent, reply lost | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Browser connection drops mid-answer | 3 / 3 |  |
| 4. Network connectivity is lost during a request | Embeddings unreachable | 3 / 3 |  |
| 5. The AI attempts the same action more than once | The model asks twice | 3 / 3 |  |
| 5. The AI attempts the same action more than once | The same request later | 3 / 3 |  |
| 5. The AI attempts the same action more than once | A retry after a lost reply | 3 / 3 |  |
| 6. Memory retrieves outdated or conflicting information | A corrected fact | 2 / 3 | ran to the end |
| 6. Memory retrieves outdated or conflicting information | An expired temporary fact | 3 / 3 |  |
| 6. Memory retrieves outdated or conflicting information | A contradiction | 2 / 3 | ran to the end |
| 6. Memory retrieves outdated or conflicting information | A correction inside one sentence | 3 / 3 |  |
| 6. Memory retrieves outdated or conflicting information | A habit learned only from repeated evidence | 3 / 3 |  |

**67 of 69 case runs passed; 148 of 150 individual checks passed.**
Interrupt to reply ended: median 0.0 ms, worst 0.0 ms (6 interruptions).
Network off to the user being told: median 0.39 s.

**About the 2 misses:** both runs (situation 6) timed out while Google's free tier was refusing requests for its
per-minute limit (429s in the server log at that minute). Both cases passed 2 of 2 when re-run. Interrupt to reply
ended is measured on the server, below one tick of the Windows clock (~15 ms), because cancelling is local.

Run on 2 Dec 2026, 15:52–16:00 IST, Gemini 3.5 Flash-Lite on the free tier, this laptop. Files:
`results/run-20261202-155225.json` and `summary-20261202-155225.md`.

### 1. The user interrupts an ongoing AI response

- **Stop mid-answer:** the reply ends as *stopped*. No piece of it arrives after the end, and the history keeps
  exactly the characters that were shown. The server ends a reply in under one Windows clock tick (the clock moves in
  ~15 ms steps), because cancelling is a local operation.
- **A new message mid-answer:** the old reply is kept up to where it was cut, marked *[the user interrupted
  here]*. The new reply follows the new instruction ("a friendly dragon", not the lighthouse).
- **Talking over the voice:** the browser reports how many characters had been *spoken*, and only those stay in the
  history. The model is never told the user heard what they didn't.
- **Observed:** Gemini sends text in large bursts. A whole 300-word answer once arrived within a second of its first
  words, and a Stop pressed after that found nothing left to stop. So in text, most interruptions land *before*
  the first words (handled by joining the messages into one request) or *while the voice is still reading* (handled
  by "heard").

### 2. The user changes an instruction during execution

Their own example, "Remind me to call Rahul at 6 PM", then "Actually, make that 7 PM", at three timings:

| When the correction lands | What happened | Mechanism |
|---|---|---|
| Before any plan (0.25 s later) | The messages joined into one request; one reminder, 19:00 | Task 1's open request |
| While the 6 PM action waits (the user typing) | 18:00 **never ran**, never reached the store; 19:00 done once | Epoch check at the gate; typing pauses the action |
| After 6 PM was saved | Changed to 19:00, not doubled | The model is told it happened, plus a code guard (`set` → `update`) |

- **Observed:** when Gemini takes longer to plan (~1.6 s) than the 1.2 s hold, the action runs as soon as it is
  planned. A late correction is then *prevented* only if the user is already typing or speaking. Otherwise it is
  *compensated* (changed, never doubled). Both paths end with exactly one 19:00 reminder.

### 3. Multiple requests arrive simultaneously

- **5 conversations at once:** each ended with exactly its own reminder. Nothing in memory is shared between
  conversations; SQLite writes queue on `BEGIN IMMEDIATE`.
- **A double send:** one reminder (the copies join one request, and the ledger and key catch any repeat).
- **Two different requests 0.1 s apart:** both carried out, once each (read together as one request).

### 4. Network connectivity is lost during a request

| Where it is lost | What the user sees | What is guaranteed |
|---|---|---|
| The model can't be reached | Within about half a second: "I couldn't get an answer… Your message is kept: press Retry" | Nothing invented, the question kept open. Retry after the network returns answers it, once |
| The answer's stream drops part-way | What arrived stays, marked *[the connection dropped here]*; "ask me to go on" | The partial answer is never presented as complete |
| A reminder is saved but its reply is lost | Done, on the second attempt | **Retried with the same idempotency key**: one reminder, one stored action |
| A message is sent but its reply is lost | "It may or may not have gone through. I did not send it again" | **Never resent**: the gateway has no idempotency, so a retry could double it |
| The browser's own connection drops mid-answer | Reconnecting shows the same conversation; the unfinished reply is marked | The reply is not finished "in the dark"; the conversation carries on |
| Embeddings can't be reached | The reply still comes; memory falls back to core, temporary and recent facts | Memory never blocks a reply |

### 5. The AI attempts the same action more than once

- **The model asks for an action twice** (a drill makes it do so for every call): the second is answered
  *not repeated*, and there is one reminder.
- **The same request in a later turn:** the store sees the same reminder and says *already exists*.
- **A retry after a lost reply:** the same key, so the store returns the first result. One reminder.

Two layers make this hold: the in-memory **ledger**, reserved when an action is *planned*, and the
**idempotency key**, which is the PRIMARY KEY of the actions table, checked and written in one transaction.

### 6. Memory retrieves outdated or conflicting information

- **A corrected fact** (12 March → 21 March): one live value. The old one is kept but superseded, and it is never
  retrieved. A partial unique index makes two live values for one key impossible in the database itself.
- **An expired temporary fact** ("in Delhi this weekend", then 7 days later): never retrieved. The answer falls back
  to the lasting fact (Pune).
- **A contradiction without a correction** ("I had a chicken burger" while vegetarian): **not overwritten**. It is
  flagged, and the next reply asks *"Are you still vegetarian, or have you changed your diet?"*
- **A correction inside one sentence** ("Arjun, no wait, Karan"): only Karan is stored. Arjun was never written.
- **A habit learned only from repeated evidence:** Python questions in three separate conversations. After the
  first, it is only *noticed* (short-term). After the third, it is long-term. A single conversation never
  promotes anything.

## 3. Failures found, and the fixes

Found while building and testing, in the order they appeared. Each fix was re-tested.

| # | Found by | What went wrong | Cause | Fix |
|---|---|---|---|---|
| 1 | Live tests (Task 1) | The server froze mid-test | Its output went to a pipe nobody read; the pipe filled | Server output goes to a log file |
| 2 | Rule test (Task 2) | Two identical actions planned at the same instant **both ran** | The ledger entry was written only after the hold, so both copies waited at the gate side by side | Reserve the ledger entry at planning time; the copy waits for the first and takes its outcome. (The database key would still have stopped it: two layers.) |
| 3 | Live tests (Task 2) | No action events reached the page | A field named `kind` clashed with the trace function's own argument, and the timeline's "never break an action" catch-all hid the error | Renamed; the catch-all now logs. The actions themselves were always correct |
| 4 | Browser (Task 2) | Typing the correction did **not** pause the 6 PM action | The page sent "typing" at most every 1.5 s, and the first message had used up that slot | Reset the throttle on send. Re-checked in the browser: 6 PM *never ran* |
| 5 | Live tests (Task 3) | Every memory update failed silently | One code path never set the operation name; the background task's error was never logged | Fixed; a failed update now logs and never stops the conversation |
| 6 | Full suite (Task 3) | A birthday stored as `03-12`, then corrected to `21-03` | The extractor chose numeric date formats, inconsistently. `03-12` reads as 3 December too | Values are stored in words ("21 March"); re-run 3 of 3 |
| 7 | Tests (Task 2/3) | A reminder for 10:30 asked at 11:05 was not set | The model asked "today or tomorrow?", which is reasonable. The test depended on the time of day | Test times moved to the evening |
| 8 | Tests (Task 2) | "Speaking pauses an action" failed 1 run in 4 | The test started "speaking" only after it saw the action waiting. When the model is slower than the hold, there is no waiting phase | The test now behaves as a user does (signals at once). This is the timing observation in situation 2 |
| 9 | Live tests (Task 3, memory consolidation) | "I go to the gym every morning" was filed as something *noticed*, not stated | The extractor blurred "said" and "shown" | First-person habit statements are stored long-term at once (a code check, plus a sharper prompt) |
| 10 | Live tests (Task 3) | A learned value read "asks about Python programming (3 of 4 conversations)" | The model copied the counter it was shown | Counters are stripped from values in code |
| 11 | Rule test (Task 3) | "Forget that I go to the gym", said before anything had been noticed, didn't stop it being learned later | There was no observation yet to mark as dismissed | Forgetting records a dismissal even then |
| 12 | Live tests (Task 4) | The local model replied by repeating the user's message word for word | A small-model failure with no guard | A reply that adds no words of its own is refused, and the cloud answers |
| 13 | Live tests (Task 4) | "Should I set a reminder for 7 PM?": the cloud model set it | Nothing stopped *any* model from acting on a question | The shared action path (Tasks 2–5) refuses actions on a question; the model offers, and a "yes" acts |
| 14 | The full re-run | 3 runs failed together at 15:14 | All three free-tier keys hit Google's per-minute quota (429) under sustained back-to-back test load; the fallback model then answered in up to 34 s | Not a code bug: they passed on re-run once the quota recovered. Test suites are now paced. A real single user doesn't approach this load, but a paid tier or more keys would be needed for heavy use |

## 4. What is still weak, and the next improvements

- **Voice has not been tried with a real microphone.** Barge-in and "heard" are tested at the protocol level; the
  browser's speech recognition and speech output are not.
- **The hold rarely prevents a late correction on its own**, because Gemini usually plans for longer than 1.2 s.
  Prevention relies on the typing or speaking signal; otherwise it is compensation. Next: start the hold from the
  moment the plan exists, for actions that can't be undone (messages).
- **One server process.** The per-conversation lock is in memory. Several processes would need it in Redis or the
  database. The idempotency keys already work across processes.
- **Memory keys can drift.** The extractor once used `sister.meera.birthday` where `sister.birthday` would do. Two
  keys for one fact could hold two values. Next: match a new key against existing ones by embedding before writing.
- **Contradictions depend on the model's judgement** of what counts as a contradiction. It is tested on clear cases.
- **Free-tier latency varies:** first words usually in 1.0–1.7 s, once 8.4 s. A reply that runs an action takes two
  model calls.
- **The model's wording** after a lost message once began "I've sent the message…" before saying it may not have
  gone through. The facts were right; the first clause claims a little too much.
- **Reminders are stored, not delivered** as notifications at their time.

## 5. Reproduce

```
copy .env.example .env                       # your Google API key(s)
python -m pip install -r requirements.txt
python -m eval.run_scenarios --runs 3        # the six situations; writes results/run-*.json and summary-*.md
python -m pytest tests                       # rule tests and live tests
```
