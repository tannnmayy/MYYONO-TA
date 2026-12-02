# Task 5: system reliability and evaluation

The full prototype (Tasks 1–3: an interruptible streaming chat with voice, safe actions, and memory) with **failure
drills**, and a **scenario runner** that tests it against the six situations the assignment names, on the real
Gemini API.

**→ The report: [docs/TESTING_REPORT.md](docs/TESTING_REPORT.md)**, with the observed behaviour, the failures found and
fixed, and what is still weak.

```
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # then put your Google API key(s) in it

python -m eval.run_scenarios --runs 3                    # the six situations, 3 runs each → results/
python -m pytest tests                                   # rule tests + live tests
python -m app                                            # the prototype, with the Drills panel: http://127.0.0.1:8000
```

## The six situations, and how each is tested

| Situation (from the assignment) | Cases in `eval/run_scenarios.py` |
|---|---|
| 1. The user interrupts an ongoing AI response | Stop mid-answer · a new message mid-answer · talking over the voice |
| 2. The user changes an instruction during execution | 6 PM → 7 PM before any plan · while the action waits · after it ran |
| 3. Multiple requests arrive simultaneously | 5 conversations at once · a double send · two requests 0.1 s apart |
| 4. Network connectivity is lost during a request | Model unreachable, then back · the stream drops part-way · a reminder done but its reply lost · a message sent but its reply lost · the browser's connection drops · embeddings unreachable |
| 5. The AI attempts the same action more than once | The model asks twice · the same request later · a retry after a lost reply |
| 6. Memory retrieves outdated or conflicting information | A corrected fact · an expired temporary fact · a contradiction · a correction inside one sentence |

Every case checks **what the server holds afterwards** (history, reminders, the message outbox, memory), read
through `GET /api/session/<id>`. Each run writes `results/run-<time>.json` (every check, every timing) and
`results/summary-<time>.md`.

## Drills: failures on demand

On the page (**Drills** panel) or from a test (`{"type": "drill", ...}` on the WebSocket):

| Drill | What it simulates |
|---|---|
| Network off | The model and embeddings are unreachable (every attempt fails as a dropped Wi-Fi would) |
| Next answer: connection drops part-way | The answer's stream breaks after a few pieces |
| Next action: it happens, its reply is lost | The action is carried out, but its confirmation never arrives |
| Next action: refused once | The service is down for one call; nothing happens |
| Slow service | Every action takes 3 s |
| The model asks for every action twice | A buggy model or framework repeating a call |
| Time travel | Pretend it is 7 days later: temporary facts expire |

## What is in this folder

The Task 3 prototype, unchanged except for the drills (`app/llm.py`, `app/actions.py`, `app/conversation.py`,
`web/`), plus `eval/run_scenarios.py` and `docs/TESTING_REPORT.md`. See the Task 1–3 READMEs for how each part
works.
