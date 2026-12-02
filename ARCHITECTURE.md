# Architecture and technical documentation

## The big picture

```mermaid
flowchart LR
    U["User<br/>text or voice"] <-->|WebSocket| S["Conversation engine<br/>history · interruptions"]
    S --> R{"Router"}
    R -->|simple or private| L["Local model<br/>(on this computer)"]
    R -->|complex| C["Cloud model<br/>(Gemini)"]
    L --> A{{"Action coordinator"}}
    C --> A
    A --> DB[("Database<br/>reminders · messages")]
    S <--> M[("Memory<br/>facts about the user")]
```

A message arrives in the browser and reaches the server over a WebSocket. The conversation engine keeps the
history. The router picks the model. Any action the model wants goes through the coordinator. Memory supplies what
is known about the user.

## Task 1: real-time conversation

**What:** a chat you can type or talk to. Replies stream word by word, and you can interrupt at any moment.

**How, and why:**
- **A WebSocket**, because the user must be able to send "stop" or a new message *while* the reply is still
  arriving. One connection carries both directions.
- **The history keeps what the user actually saw or heard**, not what the model generated. If you interrupt
  halfway, only the shown part is kept, and it is marked as cut off. With voice, the browser reports how much was
  spoken.
- **A message sent before any reply arrived joins the previous one.** "Remind me at 6… actually 7" is read as one
  request, so a correction is always read next to what it corrects.
- **Every streamed piece carries its reply's number.** Pieces from a reply that was interrupted are dropped, so an
  old answer can never appear after a new one.
- **The history is capped.** Older turns are folded into a short summary, so long conversations stay fast and
  cheap.

## Task 2: actions and interruptions

**What:** "Remind me to call Rahul at 6 PM" … "Actually, make that 7 PM". The 6 PM reminder is never created, and
the 7 PM one is created exactly once.

**How, and why:** the model only *proposes* actions. A coordinator decides whether and when they run.
- **Epochs.** Every new message raises a counter. An action planned before the latest message is outdated and is
  dropped.
- **A short hold.** An action waits about 1.2 s after the user's last message, and while they are typing or
  speaking, so a quick correction arrives before the action runs.
- **No duplicates.** An identical action in the same request is not repeated. Every action also carries an
  idempotency key that the database refuses to accept twice, even after a restart.
- **Safe retries.** If a reply is lost, a reminder is retried with the same key, so it can't be doubled. A text
  message is never retried, because it can't be checked; the user is told it may not have gone through.
- **Concurrency.** One action at a time per conversation; conversations share nothing but the database. See
  [CONCURRENCY.md](task2-action-management/docs/CONCURRENCY.md).

## Task 3: context and memory

**What:** the assistant remembers the user across conversations and keeps that memory correct.

**How, and why:**
- **Three layers:**
  - the current conversation (Task 1's history);
  - **temporary facts** that expire ("I'm in Delhi this weekend");
  - **persistent facts** ("I'm vegetarian", "I live in Pune").
- **After each reply, a background step reads what the user said** and decides what to save, update or forget.
  It runs after the reply, so the user never waits for it.
- **Each fact has a name** (`diet`, `home_city`). A correction overwrites that name, and the old value is kept as
  history. The database allows only one current value per name, so an outdated fact can't be retrieved.
- **For each new message, the most relevant facts are found by meaning** (embeddings), plus the user's core
  details.
- **A contradiction that isn't an explicit correction is not saved over the old fact.** The assistant asks the
  user instead.

## Task 4: local vs cloud

**What:** a small model on the user's computer (Qwen3-4B) answers simple turns. A larger cloud model (Gemini)
answers complex ones.

**How the choice is made** (simple rules, in this order):
1. **Private** (a card number, password, one-time code, ID or health data, or the user's Private switch): **local
   only**, never the cloud.
2. **Something is down:** use whichever model is reachable.
3. **Complex** (explain, advise, write, plan, compare, news, change an earlier action, message someone): **cloud**.
4. **Otherwise:** local first. The local model can hand the request to the cloud itself.

**Why rules and checks:**
- Rules are instant and explainable.
- Every action the small model proposes is checked in code against the user's own words before it runs.
- Only easily undone actions are allowed locally.

**Trade-offs, measured** ([details](task4-hybrid-routing/docs/TRADEOFFS.md)):
- **Speed:** 65% of turns were answered locally, at a 0.28 s median.
- **Cost:** 16 cloud calls instead of 26.
- **Reliability:** it keeps working when the network is down.
- **Privacy:** private data never leaves the computer.

## Task 5: reliability and evaluation

A test runner drives the full prototype through the six required situations:
- interruptions;
- changed instructions;
- simultaneous requests;
- network loss;
- repeated actions;
- outdated or conflicting memory.

It checks what was actually stored, not just what was said. Failures are switched on deliberately ("drills"): the
network off, a lost reply, a dropped stream. Result: **66 of 66 runs passed**. Every failure found while building,
and how it was fixed, is in the [testing report](task5-reliability/docs/TESTING_REPORT.md).
