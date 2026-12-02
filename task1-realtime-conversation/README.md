# Task 1: a real-time conversational AI

A chat you can type or talk to. Answers stream in as they are written. You can interrupt at any moment with Stop, a
new message, or your voice. A correction is always read together with what it corrects. An answer or action that
your newer words have made outdated never shows up and never runs.

```
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # then put your Google API key(s) in it
python -m app                                            # open http://127.0.0.1:8000
```

Voice: click 🎤 in Chrome or Edge, allow the microphone, and **use headphones** (otherwise it hears its own voice
and interrupts itself).

## What the task asks, and how it is met

| Requirement | How | Checked by (live, real Gemini API) |
|---|---|---|
| Text or voice input | Text chat in the browser. Voice uses the browser's speech recognition and speech output on top of the same conversation | `test_voice_barge_in_keeps_only_what_was_heard` and a manual check in Chrome |
| Contextual responses using an LLM | Gemini 3.5 Flash-Lite through Google's API, streamed. It gets the conversation history, a summary of older turns, the date and time, and the user's reminders | `test_history_gives_context` |
| Conversation history | Kept on the server, per conversation. It records **what reached the user**. It is limited to about 4,000 tokens word for word; older turns are folded into a running summary after a reply | `test_old_turns_fold_into_a_summary_that_keeps_the_facts`, `test_reconnecting_keeps_the_conversation` |
| Interruptions while the AI is answering | **Stop**, a **new message**, or **talking over the voice** ends the reply at once (measured: 15 ms after Stop) | `test_stop_keeps_only_what_was_shown`, `test_new_message_mid_reply_cuts_it_and_the_next_reply_knows` |
| Correcting or changing earlier instructions | A message sent before any reply has reached the user joins the open request ("6 PM" + "actually 7 PM" are read together). A reply cut off part-way is kept up to where it was cut, marked, so the next answer knows what you saw | `test_correction_before_any_words_joins_the_request`, `test_correction_after_the_action_ran_changes_it_not_doubles_it` |
| Outdated responses or actions never interfere | Every streamed piece carries its reply's number, and pieces from an ended reply are dropped. Only one reply runs at a time. A reply that was superseded is never stored. An action planned before your newer words is refused (an epoch check) | `test_stop_keeps…` (no piece after the end), `test_an_outdated_plan_never_acts`, the reminder tests |

**Test results (1 Dec 2026, real API):** 16 of 16 pass in about 30 s: 9 end-to-end tests against the running server
and 7 rule tests. Measured: first words in 1.66 s, the reply ended 15 ms after Stop, 564 characters shown and kept.

```
.venv\Scripts\python -m pytest tests -s      # needs the keys in .env; starts its own servers on free ports
```

## How it works

```mermaid
flowchart LR
    B["Browser<br/>chat · Stop · voice"] <-->|"WebSocket<br/>message · stop · interrupt(heard)<br/>turn_start · delta(turn) · turn_end"| S
    subgraph S["Server · one Session per conversation"]
        E{{"Epoch<br/>+1 on every message,<br/>Stop, barge-in"}}
        H[("History<br/>what reached the user<br/>window + summary")]
        R["Reply task<br/>stream · tool loop"]
        A["Reminders<br/>refuses outdated plans"]
    end
    R <-->|"stream"| G(["Gemini 3.5 Flash-Lite<br/>fallbacks: 3.1 Flash-Lite, Gemma 4"])
    E --> R
    R --> H
    R --> A
```

**One turn:** your message raises the epoch. A running reply is ended: it is cancelled, and what you had seen of it
is stored. Your message is added to the history (it joins the open request if no reply had reached you). A new reply
task streams the answer, and every piece is tagged with its turn number. When the model asks for a reminder action,
it runs only if its epoch is still the current one. A finished reply is stored, and if the history is over budget,
its oldest turns are folded into the summary in the background.

### Design decisions

1. **A streaming text chat with our own conversation server, rather than a speech-to-speech API.** Correctness lives
   in the turn logic (what counts as said, what may run), so the server owns it. Text and voice are two adapters on
   the same logic. Speech-to-speech APIs (OpenAI Realtime, Gemini Live) give lower voice latency but take that
   logic out of our hands.
2. **WebSocket.** Stop, a new message or a barge-in must reach the server while the answer is still streaming down.
   One connection carries both directions, in order.
3. **History records what reached the user, not what the model wrote.**
   - A reply nobody saw is not stored, so the next message joins the open request.
   - A reply cut off part-way is stored up to the cut, with a marker ("[the user interrupted here]").
   - With voice, the browser reports how much was actually spoken (`heard`), because speech is far slower than the
     text arrives. This rule comes from DUET, where a request counted as answered only when the reply had been
     spoken.
4. **Epochs, from DUET's coordinator.**
   - Cancelling a reply is the fast path; the epoch check is the guarantee. A plan is acted on only if no newer
     message, Stop or barge-in came after it.
   - The check and the action run in one step with no `await` between them, so in asyncio's single thread nothing
     can slip in between.
5. **One reply at a time per conversation.** A new message ends the old reply before the new one starts, so an older
   answer can never finish after a newer one.
6. **Bounded history: about 4,000 tokens word for word, plus a running summary.**
   - Every turn re-sends, and re-bills, the whole history.
   - Longer prompts delay the first word.
   - The free tier limits tokens per minute.
   - The summary is written after a reply, so it never adds latency. If it fails, the oldest turns are simply
     dropped. It keeps standing instructions (only the latest version) and facts.
7. **The model, chosen by measurement** (1 Dec 2026, this machine, free tier). Gemini 3.5 Flash-Lite gave its first
   words in about 1.7 s. Gemma 4 26B took 9.7–50 s and refused half the calls. Fallbacks: 3.1 Flash-Lite, then Gemma.
   A rate-limited key rests and the next key or model takes over.
   - Once an answer has started, it is never silently replaced by another model's answer. A failure part-way is
     shown as a dropped connection.
8. **Never silent.** "thinking…" appears at once, and "still working…" after 5 s. A failure says so, and the
   request stays open for Retry.

### What was observed

- **Gemini streams in bursts.** A whole 300-word answer can arrive within a second of its first words. So in text,
  most interruptions land *before* the first words (handled by rule 3: the message joins the open request) or *while
  the voice is still reading* (handled by `heard`). Stopping mid-text happens, but in a short window.
- **Latency varies on the free tier:** first words in 1.0–1.7 s on most turns, and one at 8.4 s.
- **A reply that runs an action takes two model steps** (decide, then confirm): about 8 s in one live run.
- **A test-harness bug worth knowing:** a server whose output went to a pipe nobody read froze mid-test once the pipe
  filled. The tests now write server output to `logs/`.

### Limits (by design, for this task)

- Conversations are kept in memory. A server restart forgets them, and nothing is remembered across conversations:
  that is Task 3.
- The reminders exist to show the epoch rule. A commit hold, an idempotency ledger, safe retries and concurrent
  requests are Task 2.
- Voice uses the browser's speech services: Chrome or Edge only, Google's servers transcribe the audio, and
  headphones are needed.
- Voice is tested automatically at the protocol level (a barge-in keeps only what was heard). The browser's
  speech recognition and speech output themselves need a manual check with a microphone.

## Files

```
app/server.py         the page, the WebSocket, a read-only session view (/api/session/<id>)
app/conversation.py   the turn loop: epochs, interruption, the tool loop, the summary
app/history.py        what reached the user; the window and the fold
app/llm.py            Gemini through Google's API: streaming, key and model fallback
app/actions.py        reminders, with the epoch check
app/config.py         settings (environment overrides)
web/                  the chat page and its voice layer
tests/                live tests (real API) and rule tests
logs/                 one JSON-lines trace per conversation (git-ignored)
```

Lineage: the epoch rule, the "answered only when delivered" rule and the "the user heard only…" note come from
DUET, my earlier full-duplex voice agent (Samsung PRISM GenAI Hackathon, Team SE7EN). Here they are rebuilt for a
streaming text-and-voice chat.
