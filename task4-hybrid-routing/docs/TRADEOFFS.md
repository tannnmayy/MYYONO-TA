# Local vs cloud: the trade-offs, measured

Two models answer this assistant:

| | **On-device** | **Cloud** |
|---|---|---|
| Model | Qwen3-4B, Q8, 4.3 GB, on llama.cpp (Vulkan) on the laptop's RTX 3060 (6 GB) | Gemini 3.5 Flash-Lite through Google's API, with fallbacks |
| Good at | Small talk, simple facts, new reminders, listing reminders | Explanations, advice, writing, planning, comparisons, knowledge, changes to earlier actions, messages to people |
| Not allowed | Anything irreversible (messages), changing or cancelling earlier actions | Nothing private |

All numbers below were measured on 2 Dec 2026, on this laptop, with `python -m eval.route_eval`: 26 labelled prompts,
each in a fresh conversation, both real models (results in `results/route-eval-*.json`).

## Latency

| Answered | Turns | Median full reply | Notes |
|---|---|---|---|
| On-device | 13 | **0.28 s** | Small talk and facts 0.15–0.45 s. A reminder took about 1.2–2 s, and 1.2 s of that is the safety hold from Task 2, not the model |
| On-device, private | 4 | 0.52 s | |
| Cloud | 9 | 0.91 s | Afternoon (0.61 s at midday). This morning on the same free tier, first words came in 1.0–1.7 s, once **8.4 s**; Gemma 4 26B took 9.7–50 s and refused half its calls |

- **The device is faster *and* steadier.** The cloud's median was close at midday, but its tail is unbounded: a
  network round trip, a shared free tier, rate limits.
- **The router itself adds nothing measurable.** The rules are regular expressions, about a millisecond.
- **A hand-up costs one device call plus one cloud call.** That happened for 1 of 26 prompts.

## Cost

| | Cloud-only design | This hybrid (the eval) |
|---|---|---|
| Cloud calls for 26 turns | 26 replies + their memory updates | **20 in total**, memory updates included (16 before memory learning read substantive questions too: learning how someone operates costs one background call per substantive turn) |
| Turns answered with no cloud call at all | 0 | 17 of 26 (**65%**): small talk and quick facts make no cloud call at all; a memory update (one cloud call) runs only when the user says something about themselves or makes a substantive request |
| Device cost | — | Fixed: a GPU the user already owns, or a one-off hardware cost; nothing per call |

- **At scale this is the main lever.** If two-thirds of everyday turns are greetings, quick facts and reminders,
  routing them on-device removes about two-thirds of the per-token bill.
- **The real price depends on the cloud model's per-token rate.** The meter (the page's Routing panel and
  `/api/metrics`) counts every cloud call and every input and output token, so the saving is measured, not assumed.

## Reliability

| Failure | What happens (tested live) |
|---|---|
| **The network or the cloud is down** (the Drills panel's network switch) | Reminders still work, on the device. Questions get a best-effort device answer, labelled *"(Answered on this device: the cloud model can't be reached right now.)"*. Requests the device hands up get an honest *"I can't reach the cloud model right now…"* |
| **The cloud fails in the middle of a request** (a broken model name) | The turn falls back to the device in the same reply. A **circuit breaker** then routes around the cloud for 20 s instead of making every request wait for it to fail |
| **The device model is not running** | Detected by a TCP probe in about a millisecond (cached 5 s). Everything goes to the cloud |
| **Both are down** | *"Neither the on-device model nor the cloud model can be reached… press Retry"*. The message is kept |
| **The device model misreads** | Every action it proposes is checked in code before anything runs (below). A failed check hands the turn to the cloud: a misreading costs a second, never a wrong action. **0 wrong on-device actions in the eval** |

### First, check the serving stack

Before judging the small model, check what serves it. llama.cpp's Vulkan build logged that flash attention was
"assigned to device CPU" while the rest ran on the GPU. With that split, **answers bled between requests**:
- *"why do cats purr?"* was answered with the previous question's answer;
- a reminder request got the previous turn's *"Hello!"*;
- hidden reasoning leaked into replies.

Restarting with flash attention off and one slot (`-fa off -np 1`) made the same 16 requests correct and identical
across repeats. Several "small model" failures seen before that were the server's fault.

### Why the small model gets guards, not trust (measured)

- **Qwen3-1.7B was tried first, and rejected.** With a long prompt full of examples it copied them ("Remind me to
  stretch" became "Call Rahul at 6 PM"). It echoed the user back, leaked its own prompt ("greetings, thanks, small
  talk: hi there!"), and once set a reminder for "hi there!".
- **Qwen3-4B with a short, example-free prompt** chose the right tool with clean arguments for every reminder,
  including "6 PM, no wait, 7 PM" → 19:00. Its one mistake: *"Should I set a reminder for 7 PM?"* became
  `set_reminder("Yes")`. **The check refused it** ("a question, not a request").
- **It sometimes writes a tool call as text**, in three shapes: JSON with `arguments`, flat JSON, and
  `ask_cloud {…}`. All three are salvaged, and any tool-call text that remains is never shown to the user.
- **Copying reaches tool schemas too.** An example in `set_reminder`'s own description ("e.g. 'Call Rahul'") came
  back as an invented reminder for "hi there!". The example was removed, and plain small talk is sent with no
  tools at all.
- **Forcing structured calls was rejected.** llama.cpp's `tool_choice: "required"` (grammar-constrained) took
  **over 4 s** on the 4B model.

The checks (`router.vet`) are all about the user's own words, not the model's:
- the action is named in the words;
- its time is the **last** time the user said (a self-correction wins);
- the request is not a question, and not something the user dropped;
- the task text comes from the words.

Only actions that are **cheap to undo** may run on-device at all.

## Privacy

| Route | What leaves the laptop |
|---|---|
| On-device | **Nothing** for the reply. Memory retrieval uses keywords, not the cloud's embeddings. A memory update (one cloud call, after the reply) happens only if the user said something about themselves or made a substantive request: never for small talk, quick facts or private turns |
| **Private** (the 🔒 switch, or detected: a card number, Aadhaar, PAN, a bank code, a password or one-time code, a health condition) | **Nothing, ever.** No reply, no embeddings, no memory update. Later cloud turns see the private turns only as *"[a private message, kept on the user's device]"*. Tested: in the eval, 0 of 4 private turns made any cloud call; in the live tests, a later cloud turn's context never contained the private code |
| Cloud | The open request, the conversation (private turns redacted), the relevant memory facts and the reminders |

- **Privacy is not just routing the current turn.** A private message must not leak *later*: through the history
  sent with the next cloud turn, through the running summary, or through memory. All three go through one
  redaction point, `History.messages(redact=True)` and `Turn.rendered(redact=True)`.
- **The detector errs towards private.** A false alarm costs answer quality: *"My card number is… can I share
  it?"* got the device's weaker *"I'm sorry, but I can't assist with that."*. A miss would send private data to a
  third party.
- **A private request the device can't handle is never handed to the cloud.** The user is told, and can switch
  Private mode off themselves.
- **Known limit:** reminders created in a private turn are stored like any other reminder. The cloud model sees
  them if it lists the reminders in a later, non-private turn. The fix is to tag private records in the store.

## When the design would change

- **On a phone instead of a laptop:** a smaller model (Gemma 4 E2B, as DUET ran) with the same guards. The rules stay
  the same, and only the hand-up rate changes.
- **When cloud prices fall or latency matters less,** the complexity rules can be loosened in one place
  (`router.complexity`).
- **With many users,** the per-conversation state and the circuit breaker would move to a shared store (Redis), and
  the device side would ship as part of the client app.
- **For a learned router:** log `route` events (they are already traced), label which turns needed the cloud, and
  train a small classifier to replace the regular expressions. Keep the privacy rule and the action checks
  deterministic.
