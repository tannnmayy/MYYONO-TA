# How concurrent requests and failures are handled

Four kinds of concurrency meet in this system. Each has one owner and one rule.

| Where things happen at once | Example | Owner | Rule |
|---|---|---|---|
| The user and the AI, in one conversation | "Actually, make that 7 PM" arrives while the 6 PM action is being planned | The **epoch** (`Coordinator.bump`) | Every message, Stop or barge-in raises the epoch. An action planned in an older epoch never runs |
| Several actions in one conversation | The model asks for two reminders; or the same one twice; or a second tab sends a copy | The **conversation lock** plus the **ledger** | One action runs at a time. An identical action already planned, running or done in this request is not run again: the copy waits for the first and takes its outcome |
| Several conversations at once | 5 users setting reminders at the same moment | **Nothing shared but the database** | Each conversation has its own coordinator, history and reply. SQLite does the rest |
| The process and the outside world | A retry after a lost reply; a crash and restart | The **idempotency key** in the store | The key is the `actions` table's PRIMARY KEY. The check and the write share one transaction (`BEGIN IMMEDIATE`), so a key can take effect only once |

## 1. A correction racing an action (their example)

```
time ─────────────────────────────────────────────────────────────────────────────────►
user   "Remind me… 6 PM"  [typing "Actually…"]            "Actually, make that 7 PM"
epoch  1 ──────────────────────────────────────────────── 2 ──────────────────────────────
reply  plans set_reminder(18:00) → waits (hold / typing)   cancelled; epoch 1 ≠ 2 → NEVER RAN
                                                           new reply reads both messages together
                                                           plans set_reminder(19:00) → done, once
```

There are three layers, one for each timing:

1. **Before the plan exists:** the new message cancels the reply. Nothing was planned, and the two messages are read
   together as one request (Task 1's open-request rule).
2. **The plan exists and is waiting:** it waits for a hold after the user's last message (1.2 s; 2.0 s after
   "actually", "no wait"; 2.5 s when the words trail off) and while the user types or speaks. A new message raises
   the epoch, and the plan **never runs**. Typing or speaking alone never voids a plan: a user who types and deletes
   only delays it.
3. **The action already ran:** it can't be un-done, only changed. The model is told what already happened ("this
   really happened; update it, do not add another"). If it still asks for a second `set_reminder` with the same
   text, code turns that into `update_reminder` (`Session._guard`). Result: one reminder, at 7 PM.

**Why the check can't be beaten by timing.** The gate's last epoch check and the start of the action happen with no
`await` between them. asyncio runs one thing at a time and only switches at an `await`, so no message can be handled
in between "is this plan still current?" and "start it". Cancelling the reply is the fast path; the epoch check is
the guarantee.

**Once an action starts, it finishes.** It runs inside `asyncio.shield`. If the user interrupts while it is running,
the reply is cancelled, but the action completes and is recorded. Cutting it in half would leave something that
happened unrecorded, and a re-plan could then do it again.

## 2. Duplicates

| Source of the duplicate | What stops it |
|---|---|
| The model asks for the same action twice | The ledger (same tool and same arguments, after normalising case, spacing, order and nulls) |
| Two identical messages at once (a double send) | They join one request (Task 1), so there is one plan |
| Two copies planned at the same instant | The ledger entry is reserved **at planning time**: the second copy waits for the first and takes its outcome. (A test found this: the first version reserved it only after the hold, and both copies got through. The database key would still have stopped the second.) |
| A retry after a lost reply | The same idempotency key: the store returns the first result and does nothing |
| The same reminder asked for again in a later request | The store finds an active reminder with the same text and time and says "already exists" |
| After a server restart | The keys are in SQLite, not in memory |

## 3. Retries: only when a retry cannot double the action

| Action class | Tools | Lost reply (timeout) | Service refused (nothing happened) |
|---|---|---|---|
| read | list_reminders | retried once | retried once |
| idempotent | set / update / cancel reminder | **retried once with the same key**: if the first attempt did happen, the store returns its result and does nothing | retried once |
| once | send_message (a gateway with no idempotency, like most SMS APIs) | **never retried**. The outcome is "unknown", and the user is told it may or may not have gone through | not retried |

A rejected input (for example "7pm" instead of "19:00") is never retried: retrying changes nothing.

## 4. Several conversations

Each conversation (one browser tab, one session id) owns its coordinator, history, reply and drills. Nothing in
memory is shared between them. The SQLite store is opened per thread in WAL mode. Every state-changing write takes the
write lock (`BEGIN IMMEDIATE`) before it checks its key, so writers queue rather than race.

## Checked by

- `tests/test_coordinator.py` (no model):
  - the hold, a new message during the hold, typing pausing an action, typing that stops;
  - two identical actions at the same instant;
  - a lost reply on idempotent and non-idempotent actions, a refusal, a rejected input;
  - an interruption while an action runs, six actions never overlapping;
  - 20 threads with one key making one reminder.
- `tests/test_live_actions.py` (real Gemini):
  - their example while the action waits, and after it ran;
  - typing and speaking pausing an action, a double send;
  - a lost reply on a reminder and on a message, a refusal;
  - five conversations in parallel.
