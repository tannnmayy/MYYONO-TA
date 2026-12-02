# Task 2: intelligent action and interruption management

> "Remind me to call Rahul at 6 PM." … "Actually, make that 7 PM."
> **The 6 PM action never runs. Only 7 PM is carried out, once.**

The chat from Task 1 (streaming, interruptible, with history, text or voice), now with actions that can't run stale,
can't run twice, and are never retried unsafely. Every action is visible on a live timeline: *planned → waiting →
done / never ran / not repeated / outcome unknown / failed*.

```
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # then put your Google API key(s) in it
python -m app                                            # open http://127.0.0.1:8000
```

Try it:
1. Type *"Remind me to call Rahul at 6 PM."*, press Enter, and **start typing** *"Actually, make that 7 PM."* at once.
   The 6 PM action waits while you type, then shows **never ran** when you send. 7 PM is done.
2. Open **Drills**, tick *"Next action: it happens, its reply is lost"*, then ask for a reminder: it is retried
   safely and done once. Do the same with *"Text Rahul that I'm late"*: it is **not** resent, and you are told it may
   not have gone through.
3. Voice: 🎤 in Chrome or Edge, with headphones. Talking pauses a waiting action just as typing does.

## How the requirements are met

| Requirement | Mechanism | Proved by (live = real Gemini API) |
|---|---|---|
| The previous action is invalidated | **Epochs**: every message, Stop or barge-in raises the epoch, and an action planned before it never runs. The **commit hold** makes a state-changing action wait 1.2 s after your last message (longer after "actually…" or a sentence left open) and while you type or speak | live: `test_their_example_correction_while_the_6pm_action_waits`, `test_typing_pauses…`, `test_speaking_pauses…` |
| Only the updated instruction is executed | The new reply reads both messages together (Task 1's open request). If 6 PM had already run, it is **changed**, not doubled: the model is told what really happened, and code turns a second `set_reminder` for the same thing into `update_reminder` | live: `test_correction_after_the_6pm_reminder_was_saved_changes_it` |
| No stale actions | The epoch check and the start of the action happen with no `await` between them (asyncio switches only at an await), so nothing can slip in between | rules: `test_a_new_message_during_the_hold_means_it_never_runs` |
| No duplicate execution | A **ledger** (same action in this request, reserved at planning time) plus an **idempotency key** that is the store's PRIMARY KEY (survives restarts and retries) plus "already exists" for the same reminder asked for again | rules: `…same_moment_run_once`, `twenty_threads…`. Live: `test_the_same_request_twice_makes_one_reminder` |
| No unsafe retries | Retries depend on the action's class. Reads are retried. Idempotent writes are retried **with the same key**, so a retry can't double them. A **once** action (sending a message) is **never** retried: a lost reply means "unknown", and the user is told | live: `test_a_lost_reply_on_a_reminder_is_retried_safely`, `test_a_lost_reply_on_a_message_is_never_resent`, `test_a_refused_reminder…` |
| Concurrent requests | One writer per conversation (a lock), shared-nothing between conversations, SQLite transactions with the key check inside. See **[docs/CONCURRENCY.md](docs/CONCURRENCY.md)** | rules: `…never_overlap`. Live: `test_parallel_conversations_do_not_interfere` |

**Test results (2 Dec 2026, real API): 39 of 39 pass.** That's 22 rule tests (coordinator, store and history, no
model), 9 live action tests, and 7 live tests showing Task 1's behaviour still holds.

```
.venv\Scripts\python -m pytest tests -s
```

## How it works

```mermaid
flowchart LR
    U["Browser<br/>chat · voice · typing signal · drills"] <-->|WebSocket| S["Session<br/>(Task 1: reply, history, epochs)"]
    S -->|"model proposes<br/>set_reminder(18:00)"| G
    subgraph C["Coordinator (from DUET)"]
        G{"Gate<br/>epoch current?<br/>quiet for the hold?<br/>not typing / speaking?"} --> L{"Ledger<br/>already planned / done<br/>in this request?"}
        L --> R["Run · retry policy by class<br/>read · idempotent (same key) · once"]
    end
    G -- "user said something new" --> X(["never ran"])
    L -- "yes" --> N(["not repeated"])
    R --> DB[("SQLite<br/>reminders · actions(key PRIMARY KEY)<br/>outbox")]
    R --> O(["done · unknown · failed"])
```

The model only **proposes** an action. The coordinator decides **whether and when** it runs. Every outcome is sent to
the page's timeline and written to `logs/<session>.jsonl`.

## Design decisions, and why

1. **The coordinator is ported from DUET**, my full-duplex voice agent (Samsung PRISM GenAI Hackathon, Team SE7EN),
   where it kept 0 stale and 0 duplicate actions across a 66-scenario spoken test suite. The ideas are DUET's; the
   code is rebuilt for a chat with typing and browser speech.
2. **Epoch, hold and cancel are three layers for three timings.** Cancelling is cheap and early. The hold moves late
   corrections *before* the action, so it rarely has to be undone. The epoch check is the guarantee. Cancelling alone
   can't recall an action that already started.
3. **The hold barely costs time.** It counts from your last message and overlaps the model's own thinking (about
   1.5–2 s), so it has usually passed by the time a plan exists. What protects that window in practice is **typing or
   speaking**, which pauses the action, and the open-request rule.
4. **Only messages void a plan.** Typing or speech without a message (deleted text, a cough) only delays it, up to 4 s
   after the last sign of activity. Otherwise a user who started typing and changed their mind would silently lose a
   valid action. (From DUET: "only words void a plan".)
5. **Two de-duplication layers.** The in-memory ledger is immediate and catches the model's own repeats. The
   database key is the guarantee that survives retries, races and restarts.
6. **"Exactly once" is impossible over a link that can lose replies.** What this does is *at-most-once execution*
   plus *idempotent retries*, which gives "effectively once". When neither is possible (a message gateway without
   idempotency), the outcome is **unknown** and the user is told. It is never retried blindly.
7. **"Changed, not added" is enforced in code, not only in the prompt.** Small models forget instructions. The guard
   applies only to a reminder an *earlier plan of the same request* set, so "remind me at 8 and at 20" still makes
   two.
8. **A question is not a request.** "*Should I* set a reminder for 7?" asks for an opinion, so no model may act on
   it; the model answers and offers. "*Can you* remind me at 7?" is a polite request, and it acts. A plain "yes"
   afterwards does it.
9. **The drills are part of the product.** Real failures are rare at demo time, so the page can cause them on demand
   (a slow service, a lost reply, a refusal) and show the handling live.

## What was found while testing

- **A question was acted on.** For "Should I set a reminder for 7 PM to call my mother?", the cloud model set the
  reminder. A check in the action path now refuses actions when the latest message is a question (not a polite
  request). The model answers and offers instead, and a "yes" then does it. Tested live.

- **A race in the ledger** (rule test): two identical actions planned at the same instant both got through, because
  the ledger entry was written only after the hold. It is now reserved at planning time. The database key would
  still have stopped the second copy.
- **Timeline events silently lost** (live tests): an event field named `kind` clashed with the trace function's own
  argument, and the timeline's "never break an action" catch-all hid the error. The actions themselves were correct.
  The field was renamed, and the catch-all now logs.
- **Typing did not pause the correction** (browser): the page sent the "typing" signal at most every 1.5 s, and the
  first message had used up that slot. The 6 PM action ran, and was then correctly *changed* to 7 PM. The throttle now
  resets on send, and the browser check shows 6 PM **never ran**.
- **Wording:** after a lost message reply, the model once said "I've sent the message… it may or may not have gone
  through". The facts are right (unknown, not repeated), but "I've sent" claims slightly too much.

## Limits

- Reminders are stored but not delivered as notifications: firing them at their time is outside this task.
- The message gateway is simulated (it writes to an `outbox` table), so that a non-idempotent action can be shown
  honestly.
- One server process. Several processes would need the per-conversation lock moved to the database or Redis. The
  idempotency keys already work across processes.

## Files (new or changed since Task 1)

```
app/coordinator.py    epochs · commit hold · typing/speaking pause · ledger · retry policy · one writer · shield
app/store.py          SQLite: reminders, actions(idempotency key PRIMARY KEY), outbox; the message gateway
app/actions.py        tool declarations, each tool's retry class, the executor, the drills
app/conversation.py   every action through the coordinator; the "change, don't add" guard; activity and drills
web/                  the action timeline, typing and speaking signals, drills, messages sent
docs/CONCURRENCY.md   the concurrency and failure explanation the task asks for
tests/                test_coordinator.py (rules), test_live_actions.py and test_live.py (real API)
```
