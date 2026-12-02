# Task 3: context and memory

It remembers you across conversations, keeps what it remembers correct, finds the part that matters for each
message, and **learns how you operate from what you keep doing**, not only from what you say. Built on Tasks 1 and 2: streaming chat with interruption and voice, and actions that never run stale or
twice.

```
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # then put your Google API key(s) in it
python -m app                                            # open http://127.0.0.1:8000
```

Try it: *"I'm vegetarian and I live in Pune. This weekend I'm in Delhi for a wedding."* Then click **Session → New
conversation** and ask *"Suggest dinner for tonight"*. The **Memory** panel shows what it knows (✕ to delete). **Used
for the last reply** shows which facts were retrieved and why. **Drills → Time travel** jumps 7 days ahead: the Delhi
fact expires and Pune is back.

## The layers

| Layer | Example | How long it lives | Where |
|---|---|---|---|
| Conversation context | everything said in this chat | this conversation | Task 1's history: recent turns word for word, plus a running summary |
| **Temporary facts** | "I'm in Delhi this weekend", "I have a cold" | until an **expiry** set when saved | `memories`, `kind = temporary`, `expires_at` |
| **Observations** (short-term) | *noticed*, never said: keeps asking about Python, mentions the gym | until seen in 3 conversations, or 30 days unseen | `observations`: which conversations each was seen in |
| **Persistent facts** (long-term) | name, home city, diet, family, job, and habits learned from observations | until corrected or forgotten | `memories`, `kind = persistent` |

### How short-term becomes long-term

```mermaid
flowchart LR
    S["You SAY it<br/>'I'm vegetarian'"] -->|strong evidence| LT[("Long-term memory")]
    N["It NOTICES it<br/>you ask about Python"] --> O["Observation<br/>seen in 1 conversation"]
    O -->|"seen again in another conversation"| O2["seen in 2"]
    O2 -->|"3 separate conversations"| LT
    O -->|"matches something already known"| R["Reinforce it<br/>(confirmed +1, no duplicate)"]
    O -->|"not seen for 30 days"| F["Fades away"]
    LT -->|"you delete it / 'forget that'"| X["Dismissed: never relearned"]
```

- **Something you say about yourself goes straight to long-term memory.** You said it, so that's strong evidence.
- **Something it notices starts short-term.** One Python question might be for a friend. Three conversations about
  Python means it's an interest. Counting *separate conversations*, not messages, stops one long chat from looking
  like a habit.
- **A match reinforces; it doesn't duplicate.** "Just got back from the gym", after "I go to the gym every
  morning", confirms the existing memory.
- **Unrepeated evidence fades,** so a one-off doesn't become part of who you are.
- **You stay in control.** Delete a learned habit, or say "forget that", and it is never learned back from
  observation.

Memory belongs to the **user**, not the conversation. It is in SQLite (`data/memory.db`), so it survives new
conversations and server restarts.

## How the requirements are met

| Requirement | How | Proved by (live = real Gemini API) |
|---|---|---|
| Retain information from previous conversations | After each reply, a background **extractor** (one Flash-Lite call, JSON) turns the user's new words into memory operations. They're stored per user in SQLite | live scenario 1 (a new conversation knows the diet and the allergy) |
| Retrieve relevant context | Each fact is **embedded when saved** (`gemini-embedding-001`). Each message is embedded once, and the closest facts (cosine ≥ 0.45, top 8) go into the prompt. Core identity and active temporary facts are always included | `test_retrieval_picks_what_is_relevant` ("gift for my sister?" ranked the sister's birthday first, 0.66) |
| Temporary vs persistent | The extractor classifies each fact. Temporary facts get an expiry, and when unsure it picks temporary. Expired facts are never retrieved | live scenario 3 (Delhi now; Pune a week later, with Delhi not even retrieved) |
| Update on correction | Facts are **named slots**. A correction writes the same key, and the old row is kept but superseded. A partial unique index makes two live values for one key impossible | live scenarios 2 and 4. Rules: `test_the_database_refuses_two_live_values_for_one_key` |
| At least 3 scenarios | Seven, below | `tests/test_live_memory.py` |
| *Beyond the task:* learning how the user operates | Observations promoted to long-term memory on repeated evidence (above) | live scenarios 6 and 7; 5 rule tests |

### The scenarios (each test checks the database, not just the reply)

1. **A preference, in a new conversation:** "I'm vegetarian, and I'm allergic to peanuts." In a fresh conversation,
   "suggest a dinner dish" gave *"Vegetable stir-fry with tofu."*, with `diet` among the retrieved facts.
2. **A correction:** Priya's birthday "12 March", then "sorry, it's 21 March". One live value, 21 March, with
   12 March kept as superseded. A new conversation answers 21 March.
3. **Temporary vs persistent:** "I live in Pune. This weekend I'm in Delhi." `home_city = Pune` is persistent;
   `current_location = Delhi` is temporary, with an expiry. "Which city am I in?" gives Delhi, and after time travel,
   Pune.
4. **A correction inside one sentence:** "My manager is Arjun, no wait, it's Karan." Only Karan is stored. Arjun is
   **never written at all**, not even as a superseded row.
5. **Forget, and a contradiction:** "forget my peanut allergy" removes it. "I had a chicken burger yesterday" is
   **not** saved over "vegetarian": the next reply asks *"Are you still vegetarian, or have you changed your diet?"*
6. **A habit learned, never stated:** Python questions in three separate conversations.
   - After the 1st and 2nd: an observation only, nothing long-term.
   - After the 3rd: `interest.python = asks about Python programming` is long-term ("noticed in 3 conversations").
   - A 4th conversation, "suggest a weekend project", got *"Build a simple script in Python that automatically
     organizes your downloads folder…"*.
7. **Stated, then reinforced:** "I go to the gym every morning before work" is long-term at once. In a later
   conversation, "just got back from the gym" **reinforces** it (confirmed 2) instead of adding a second memory.

## Design decisions, and why

1. **"What is true" and "what is relevant" are separate jobs.**
   - Most memory systems use one mechanism (a vector store) for both. That's how they return outdated facts: a
     correction just adds a second note.
   - Here, slots keep the facts correct, with one live value per key enforced by the database. Embeddings only
     *find* facts.
2. **A dedicated extractor, not the chat model calling a `remember` tool.**
   - Small models often forget to call such a tool. A dedicated pass is consistent, and it runs after the reply, so
     you never wait for it.
   - Trade-off: a fact is stored a second or two after you say it. Within the same conversation, the history
     already has it.
3. **Memory writes are actions** through Task 2's coordinator. They're written once (idempotency keys), and never
   from words you have since changed.
   - If you say something new before a write runs, nothing from that update is applied. The extractor's position
     stays put, so the next update reads those words *together with* the new ones. (DUET's rule: re-plan on all the
     words.)
4. **Contradictions are asked about, never overwritten.**
   - An explicit correction ("actually", "I moved to") overwrites.
   - An implicit contradiction ("I had chicken" while vegetarian) only creates a question for the next reply.
5. **Temporary when unsure.** An expired fact is a smaller mistake than a wrong permanent one.
6. **Retrieval never blocks a reply.**
   - If embeddings are unavailable, it falls back to core, temporary and recent facts (mode `fallback`, shown in the
     panel).
   - If the memory store fails, the reply goes ahead without it.
7. **Each fact shows its age in the prompt** ("noted 3 days ago", "temporary, until Sun 23:59"). The prompt also
   says the user's words today win over memory.
8. **The user stays in control:** the Memory panel shows everything stored for them, with delete.

## What was found while testing

- **A stated habit filed as an observation.** The extractor filed "I go to the gym every morning" as something
  *noticed*, so it would have needed three conversations. A code check now treats first-person habit statements ("I
  go… every morning", "I always…", "I love…") as stated, and stores them long-term at once.
- **The counter copied into a value.** A learned value read "asks about Python programming (3 of 4
  conversations)", copied from the prompt. Such counters are stripped in code.
- **Forgetting before anything was noticed** ("forget that I go to the gym") didn't stop the habit being learned
  later. Forgetting now records a dismissal even when there's nothing to dismiss yet. A rule test found this.

- **Every memory update crashed silently** (live tests): one code path never assigned the operation name, and the
  background task's error went unlogged. The extractor's own output was right (`diet = vegetarian, persistent`…).
  Fixed, and a crash in the update now logs and never stops the conversation.
- **Ambiguous dates** (full suite): Priya's birthday was stored as `03-12`, then corrected to `21-03`. The memory
  logic was right (one live value, the old one superseded), but the extractor chose numeric formats inconsistently,
  and `03-12` also reads as 3 December. Values are now stored in words ("21 March"); the scenario re-ran 3 of 3.
- **A time-of-day test:** asking for a 10:30 reminder at 11:05 made the model ask "today or tomorrow?". Reasonable,
  but the test assumed it would set it. The test times moved to the evening.
- **Timing, not a bug:** when Gemini takes longer to plan (about 1.6 s) than the 1.2 s hold, an action runs as soon
  as it is planned. A late correction is then *prevented* only if you are already typing or speaking. Otherwise it
  is *compensated*: the reminder is changed, never doubled. The tests now behave like a real user, signalling at once.

**Test results (2 Dec 2026, real API):** 64 tests. In the final run, 62 passed. One failure was an over-strict test (fixed); the other hit Google's free-tier rate limit, and both passed when re-run. It covers the memory rules
(11), memory scenarios live (6), the coordinator and store rules (18), Task 2's actions live (9), and Task 1's chat
live (7).

## Files (new or changed since Task 2)

```
app/memory.py         the store (slots, tiers, expiry, supersede, unique index), retrieval (embeddings), the extractor
app/conversation.py   the user id; retrieval before each reply; memory updates after it; questions for contradictions
app/actions.py        remember / forget_memory as idempotent actions (embedded when saved)
app/llm.py            JSON mode, and embeddings through the same key pool
web/                  the Memory panel (with delete), "used for the last reply", time travel
tests/                test_memory_rules.py (rules), test_live_memory.py (the scenarios, live)
```
