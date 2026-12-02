# YUNO Technical Assignment, Round 2 (Tanmay Singh)

One prototype, built in five steps. **Each folder is a complete, runnable project**, and each one builds on the one
before it:

| Folder | Task | What it adds |
|---|---|---|
| [`task1-realtime-conversation`](task1-realtime-conversation) | 1. Real-time conversational AI | Streaming chat (text or voice) with history; interrupt at any time; corrections; outdated replies never shown |
| [`task2-action-management`](task2-action-management) | 2. Action & interruption management | Actions (reminders, messages) that can never run stale, twice, or be retried unsafely |
| [`task3-memory`](task3-memory) | 3. Context & memory | Memory across conversations: temporary vs persistent facts, corrections, retrieval by meaning |
| [`task4-hybrid-routing`](task4-hybrid-routing) | 4. Local vs cloud | A local model (Qwen3-4B) for simple turns, a cloud model (Gemini) for complex ones, with rule-based routing |
| [`task5-reliability`](task5-reliability) | 5. Reliability & evaluation | Failure drills, and a runner that tests the six required situations ([report](task5-reliability/docs/TESTING_REPORT.md)) |

## How it works

```mermaid
flowchart LR
    U["Browser<br/>text or voice"] <-->|WebSocket| S["Conversation<br/>history · epochs · interruptions"]
    S --> R{"Router<br/>(Task 4)"}
    R -->|simple / private| L["Local model<br/>Qwen3-4B"]
    R -->|complex| C["Cloud model<br/>Gemini 3.5 Flash-Lite"]
    L --> CO{{"Coordinator (Task 2)<br/>hold · epochs · ledger · keys"}}
    C --> CO
    CO --> DB[("SQLite<br/>reminders · actions · memory")]
    S <--> M["Memory (Task 3)<br/>slots · expiry · embeddings"]
```

**The core ideas:**

1. **A reply only counts once it reaches the user** (Task 1). If you interrupt, the history keeps only what you saw
   or heard. A correction sent before any reply is read together with what it corrects.
2. **The model proposes; the coordinator decides** (Task 2).
   - Every action is checked against an **epoch**: anything you said after the plan makes it outdated, so it never
     runs.
   - It waits for a short **hold** while you are still typing or speaking.
   - It runs **at most once**: an in-memory ledger, plus an idempotency key the database enforces.
   - It is retried only when a retry can't double it.
3. **"What is true" and "what is relevant" are separate jobs** (Task 3).
   - Facts are named slots with one live value each; a correction supersedes the old value.
   - Temporary facts expire.
   - Embeddings only *find* the relevant facts.
4. **The cheapest safe model answers** (Task 4).
   - Rules route each turn in about 1 ms.
   - Private data never leaves the device.
   - Every action the local model proposes is checked in code before it runs.

## Results (real APIs, measured)

| Task | Evidence |
|---|---|
| 1 | 16/16 tests (9 live). First words ~1.7 s; a reply stops ~15 ms after you interrupt |
| 2 | 39/39 tests. "6 PM → actually 7 PM": 6 PM **never ran**, 7 PM ran once; a question ("should I set…?") is never acted on |
| 3 | 64 tests, 7 live memory scenarios: a corrected fact is never retrieved; contradictions are asked about; a habit seen in 3 separate conversations is learned long-term, a one-off is not |
| 4 | 26/26 routed correctly; **65%** of turns on-device at 0.28 s median; 0 wrong local actions; 0 private leaks ([trade-offs](task4-hybrid-routing/docs/TRADEOFFS.md)) |
| 5 | **67/69** scenario runs (the 2 misses: Google's free-tier per-minute limit, both passed on re-run), across all six required situations |

## Documents

- **[ARCHITECTURE.md](ARCHITECTURE.md)**: the architecture and the reasons behind each choice, in plain terms
- Each task folder's `README.md`: what it does, its design decisions, what was found while testing
- [Concurrency](task2-action-management/docs/CONCURRENCY.md) ·
  [Local vs cloud trade-offs](task4-hybrid-routing/docs/TRADEOFFS.md) ·
  [Testing report](task5-reliability/docs/TESTING_REPORT.md)

## How to reproduce it on your machine

You need **Python 3.11** and a free **Google AI Studio API key** (https://aistudio.google.com/apikey).

1. Download the code:
   ```
   git clone https://github.com/tannnmayy/MYYONO-TA.git
   cd MYYONO-TA/task3-memory
   ```
   (Any task folder works the same way. `task3-memory` has Tasks 1-3 together; `task4-hybrid-routing` adds the
   local model.)
2. Install:
   ```
   python -m venv .venv
   .venv\Scriptsctivate            (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Add your key: copy `.env.example` to `.env` and put your key after `GOOGLE_API_KEYS=`.
4. Start it:
   ```
   python -m app
   ```
   Open **http://127.0.0.1:8000** in Chrome. Type, or click the microphone (use headphones).
5. Check it:
   ```
   python -m pytest tests
   ```
   (The tests talk to the real model, so they need the key and an internet connection.)

**For Task 4's local model (optional):** install [Ollama](https://ollama.com), run `ollama pull qwen3:4b`, and add
these lines to `.env`:
```
LOCAL_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_MODEL=qwen3:4b
```
Without a local model, Task 4 still works and sends every turn to the cloud.

**For Task 5's scenario report:** in `task5-reliability`, run `python -m eval.run_scenarios --runs 3`.
