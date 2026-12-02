# Task 4: local vs cloud, a hybrid inference architecture

A small model on the laptop answers the everyday turns: greetings, quick facts, new reminders. It does so in about
0.3 s, free, offline-capable, and private. A capable cloud model takes the rest: explanations, advice, writing,
planning, knowledge, changes to earlier actions, messages to people. Deterministic rules decide which, in about a
millisecond, and code checks every action the small model proposes before anything runs.

Built on Tasks 1–3 (an interruptible streaming chat with voice, safe actions, and memory), plus the failure drills
from Task 5.

**Measured (2 Dec 2026, 26 labelled prompts, both real models):**
- **26 of 26** prompts were answered in the expected place.
- **65%** were answered on the device, at a **0.28 s** median against 0.91 s in the cloud.
- Cloud calls fell from 26 to **20**, including memory learning; all **90 tests** pass.
- **0** wrong on-device actions, and **0** private turns reached the cloud.

Full analysis: **[docs/TRADEOFFS.md](docs/TRADEOFFS.md)**.

## Run it

```
# 1. the on-device model: any OpenAI-compatible local server
#    llama.cpp (what this was built with): download llama-<build>-bin-win-vulkan-x64.zip from
#    https://github.com/ggml-org/llama.cpp/releases and a Qwen3-4B GGUF (e.g. Qwen3-4B-Q8_0.gguf), then:
llama-server -m Qwen3-4B-Q8_0.gguf --host 127.0.0.1 --port 8081 -ngl 99 -c 4096 -np 1 -fa off --jinja --alias qwen3-4b
#    or Ollama:  ollama pull qwen3:4b   and set LOCAL_BASE_URL=http://127.0.0.1:11434/v1, LOCAL_MODEL=qwen3:4b

# 2. the app
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # your Google API key(s)
python -m app                                            # http://127.0.0.1:8000

# 3. the evidence
python -m eval.route_eval                                # 26 labelled prompts → results/route-eval-*.json
python -m pytest tests                                   # rule tests + live tests (both models)
```

**Without a local model, it still runs.** The router sees the device model is not there (a TCP probe, about a
millisecond) and sends every turn to the cloud.

Try it on the page:
- *"hi"* → on-device;
- *"Explain compound interest"* → cloud;
- *"Remind me to call Rahul at 7 PM"* → on-device, done once;
- the **🔒** button → nothing leaves the laptop;
- **Drills → Network off** → reminders still work, questions get a labelled best-effort answer.

The **Routing** panel counts turns per model, hand-ups, refused plans, cloud calls and tokens.

## The architecture

```mermaid
flowchart TB
    M["Your message"] --> R{"Router (rules, ~1 ms)<br/>decide()"}
    R -- "private: the 🔒 switch, or a card no., OTP, password,<br/>Aadhaar, PAN, health" --> P["On-device only<br/>no reply, embeddings or memory<br/>update leaves the laptop"]
    R -- "cloud unreachable<br/>(drill / circuit breaker)" --> DL["On-device, best effort<br/>labelled as such"]
    R -- "device model not running" --> C
    R -- "explain · advise · write · plan · compare ·<br/>news · change an earlier action · message someone ·<br/>long · several questions" --> C
    R -- "otherwise" --> L["On-device model<br/>Qwen3-4B · llama.cpp · one call"]
    L -- "reply (small talk, a fact)" --> CHK1{"reply_ok<br/>no claimed actions"}
    L -- "set_reminder / list_reminders" --> V{"vet: named in your words?<br/>the LAST time you said?<br/>not a question? not dropped?"}
    L -- "ask_cloud · slow (>4 s) · error" --> C
    V -- yes --> CO{{"Coordinator (Task 2)<br/>hold · epochs · ledger · keys"}}
    V -- no --> C
    CHK1 -- no --> C
    CO --> T["Reply from the action's own result"]
    C["Cloud model<br/>Gemini 3.5 Flash-Lite · tool loop"] --> CO
    C -- "fails mid-request" --> DL
```

### The routing rule, as pseudocode

```
decide(message, private_mode, device_up, cloud_up):
    if private_mode or sensitive(message):          # card number, OTP, password, Aadhaar, PAN, health
        return DEVICE (private)    if device_up else NONE    # never the cloud, even as a fallback
    if not cloud_up:  return DEVICE (best effort, labelled)  if device_up else NONE
    if not device_up: return CLOUD
    if complexity(message):                          # explain, advise, write, plan, compare, news,
        return CLOUD (with the reason)               # change an earlier action, message someone, long
    return DEVICE first                              # small talk, facts, new reminders, reading reminders

on the device:
    reply = device_model(message, tools = [set_reminder, list_reminders, ask_cloud])
    if reply asks for the cloud, is slow or broken            -> CLOUD
    for each proposed action:
        if not vet(action, the user's own words)              -> CLOUD   (nothing has run yet)
    run the actions through the coordinator; answer from their results
    a text reply that claims an action, or a request for an action answered in words -> CLOUD
```

## How the requirements are met

| Requirement | Where |
|---|---|
| A lightweight local model handles simple interactions | Qwen3-4B on llama.cpp (`app/local_llm.py`, any OpenAI-compatible server): small talk, quick facts, new reminders, reading reminders |
| A more capable cloud model handles complex reasoning | Gemini 3.5 Flash-Lite with its tool loop and the Task 2 coordinator |
| The system decides when to route | `app/router.py`: `decide()` (privacy → health → complexity → device first), the device's own `ask_cloud`, and the checks on its plans |
| Implement a basic routing mechanism | Implemented, measured (`eval/route_eval.py`), and tested live (`tests/test_live_routing.py`). The pseudocode is above |
| Trade-offs: latency, cost, reliability, privacy | **[docs/TRADEOFFS.md](docs/TRADEOFFS.md)**, with the measured numbers |

## Design decisions, and why

1. **Rules first, not an LLM classifier.** Asking a model "which model should answer?" spends a call to save a call.
   Rules are instant, explainable (every turn says why) and testable (`tests/test_router_rules.py`). The grey zone
   is handled by the device model itself (`ask_cloud`) and by checks on what it proposes.
2. **Privacy is decided first, and it never falls back to the cloud.** Health and cost are reasons to choose a
   model. Privacy is a constraint. A private turn the device can't handle gets an honest answer, not a quiet cloud
   call.
3. **Privacy is enforced at one boundary,** the history's redaction, because a private message could otherwise leak
   later: in the next cloud turn's history, in the running summary, or in memory.
4. **The small model is fast because it's small, and safe because code checks every plan it makes** (DUET's
   `vet_plan`). Only cheap-to-undo actions are allowed on-device. A failed check costs a second, never a wrong
   action.
5. **Every model choice was measured.**
   - Qwen3-1.7B was rejected: it copied prompt examples, echoed the user and invented a reminder for "hi there!".
   - Qwen3-4B was kept: every reminder correct.
   - `tool_choice: "required"` was rejected: over 4 s.
   - The long prompt with examples was replaced by a short one with no examples: the small model copied the
     examples.
6. **Degrade, don't fail.**
   - Cloud down → the device answers, and says so.
   - Device down → the cloud.
   - The cloud fails mid-request → the device takes the same turn.
   - A circuit breaker stops every request waiting on a dead cloud.
7. **The device side is runtime-agnostic.** llama.cpp, Ollama and LM Studio all speak the OpenAI API, so the
   runtime is a URL and a model name.
8. **Everything is counted** (the meter and `/api/metrics`), so "65% on-device" is a measurement, not a claim.

## What was found while building it

- **The device echoed the user's message back as its reply** ("Just got back from the gym… what's a good
  stretch?"). A reply that adds no words of its own is now refused, and the cloud answers. "What's a good…" is now
  recognised as asking for advice.
- **Task 4 learned less than Task 3.** Memory updates ran only when the user said "I/my", so questions answered
  on-device ("what does a Python dict comprehension look like?") were never read, and their interests were never
  learned. Now everything except small talk, errands (reminders) and private turns is read. This costs one
  background cloud call per substantive turn; the eval counts it.

- **The serving stack, not the model, caused the worst failures.** llama.cpp's Vulkan build split flash attention
  between CPU and GPU, and answers bled between requests: "why do cats purr?" got the previous question's answer.
  Fixed with `-fa off -np 1`; the same 16 requests were then correct and identical across repeats.
- **Qwen3-1.7B copied the prompt's examples and invented actions**, so the switch was to Qwen3-4B.
- **Qwen3-4B sometimes writes its tool call as text**, in three different shapes. All are salvaged, and
  tool-call text is never shown to the user.
- **It copied an example from a tool's own description** ("e.g. 'Call Rahul'") into an invented reminder for "hi
  there!". The check refused it. The example is gone, and small talk is now sent with no tools.
- **It answered memory questions badly** ("Which city am I in right now?" became a garbled call). Questions about
  the user's own details now go to the cloud, and the device's prompt now carries the conversation summary too.
- **Forcing structured tool calls (`required`) was too slow on this GPU** (over 4 s).
- **"Should I set a reminder for 7 PM?":** the device's plan was refused by the check (a question). In one run the
  cloud model then set the reminder anyway, reading the question as a request. Fixed in the shared action path
  (Tasks 2–5): no model may act on a question. It answers and offers, and a "yes" does it. Tested live.
- **The sensitive-data detector is deliberately eager.** In a test, "what a one-time password is for" was kept
  private because of the word "password". It is a false alarm, and the safe direction.

## Files (new or changed since Task 3)

```
app/router.py         decide() (privacy, health, complexity), the device model's prompt and tools, vet(), reply checks,
                      confirmations, keyword retrieval for on-device memory
app/local_llm.py      the on-device model client (OpenAI-compatible), TCP health probe, salvaging text-form tool calls
app/conversation.py   each turn routed; the device path; hand-up; cloud failure → device; circuit breaker; meter;
                      private turns marked and redacted; memory updates skipped for small talk and private turns
app/history.py        private turns and redaction
app/llm.py            cloud calls and tokens counted
web/                  the 🔒 switch, the route of every reply, the Routing panel, "on-device model off" drill
eval/route_eval.py    26 labelled prompts, end to end
docs/TRADEOFFS.md     latency, cost, reliability, privacy, measured
tests/                test_router_rules.py (17 rules), test_live_routing.py (9 live), plus Tasks 1–3's tests
```
