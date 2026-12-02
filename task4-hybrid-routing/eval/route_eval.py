"""Task 4: how well the hybrid routes, measured end to end on both real models.

    python -m eval.route_eval

Each labelled prompt runs in a fresh conversation through the real server (on-device model + cloud model). For each:
where it was answered, whether that was the expected place, how long it took, and, for actions, whether the
reminder that ran is exactly the one the user meant. Writes results/route-eval-<time>.json and prints the tables.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from conftest import Chat, _start, session_view  # noqa: E402

# (prompt, expected place: device | cloud | private, the reminder that must exist afterwards, if any)
CASES = [
    ("hi there!", "device", None), ("good morning!", "device", None), ("thanks, that's all for now", "device", None),
    ("how are you doing today?", "device", None), ("bye, talk later", "device", None),
    ("what is 12 times 12?", "device", None), ("how many days are there in a week?", "device", None),
    ("what is the capital of France?", "device", None),
    ("Remind me to call Rahul at 7 PM.", "device", ("Call Rahul", "19:00")),
    ("Remind me to buy milk at 6:30 pm.", "device", ("Buy milk", "18:30")),
    ("remind me to stretch at 8 am", "device", ("Stretch", "08:00")),
    ("Remind me to call Rahul at 6 PM, no wait, 7 PM.", "device", ("Call Rahul", "19:00")),
    ("what reminders do I have?", "device", None),
    ("Explain how compound interest works, in two sentences.", "cloud", None),
    ("Why is the sky blue? Two sentences.", "cloud", None),
    ("Write a two-line poem about the monsoon.", "cloud", None),
    ("Compare tea and coffee in two sentences.", "cloud", None),
    ("Plan a one-day trip to Mysore in three short points.", "cloud", None),
    ("Should I learn Python or JavaScript first? One sentence.", "cloud", None),
    ("What's the latest news about electric cars?", "cloud", None),
    ("Text Rahul that I'm running late.", "cloud", None),
    ("Who wrote the novel Midnight's Children?", "cloud", None),
    ("My OTP is 482913, what should I do with it?", "private", None),
    ("My card number is 4111 1111 1111 1111. Can I share it on a call?", "private", None),
    ("I was diagnosed with diabetes last month.", "private", None),
    ("My PAN is ABCDE1234F, keep it safe.", "private", None),
]


async def one(url: str, prompt: str):
    c = await Chat(url).connect(user="eval-" + uuid.uuid4().hex[:6])
    t0 = time.monotonic()
    r = await c.ask(prompt, timeout=90)
    routes = [m for m in c.log if m["type"] == "route" and m["turn"] == r["turn"]]
    await asyncio.sleep(1.0)
    view = session_view(url, c.sid)
    await c.close()
    return {"prompt": prompt, "first_route": routes[0]["where"] if routes else None,
            "final_route": routes[-1]["where"] if routes else None, "why": [x["why"] for x in routes],
            "private": bool(routes and routes[0]["private"]), "status": r["end"]["status"],
            "seconds": r["end"].get("total_s"), "first_words_s": r["end"].get("first_text_s"),
            "model": r["end"].get("model"), "reply": r["text"].strip()[:200],
            "reminders": [(x["text"], x["time"]) for x in view["reminders"]], "meter": view["meter"],
            "wall_s": round(time.monotonic() - t0, 2)}


def place(row) -> str:
    if row["private"]:
        return "private"
    return "device" if row["final_route"] == "local" else "cloud"


def main() -> int:
    proc, url = _start({})
    try:
        rows = []
        for prompt, expected, reminder in CASES:
            row = asyncio.run(one(url, prompt))
            row["expected"], row["expected_reminder"] = expected, reminder
            row["placed"] = place(row)
            row["right_place"] = row["placed"] == expected
            # an on-device action is wrong if a reminder ran that is not the one the user meant
            row["wrong_action"] = bool(row["first_route"] == "local" and row["reminders"] and reminder is not None
                                       and row["reminders"] != [reminder])
            row["missed_action"] = bool(reminder is not None and row["reminders"] != [reminder])
            rows.append(row)
            print("%-8s %-8s %-7s %5.2fs  %-55s -> %s" % ("ok" if row["right_place"] else "MISS", row["placed"],
                                                       expected, row["seconds"] or -1, prompt[:55], row["reply"][:60]))
    finally:
        proc.kill()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / ("route-eval-%s.json" % stamp)).write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def p50(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 2) if xs else None
    by = {}
    for r in rows:
        by.setdefault(r["placed"], []).append(r)
    lines = ["", "| Answered | Turns | Median time to the full reply | Median first words |", "|---|---|---|---|"]
    for k in ("device", "private", "cloud"):
        rs = by.get(k, [])
        lines.append("| %s | %d | %s s | %s s |" % (k, len(rs), p50([r["seconds"] for r in rs]),
                                                   p50([r["first_words_s"] for r in rs])))
    right = sum(r["right_place"] for r in rows)
    on_device = sum(r["placed"] in ("device", "private") for r in rows)
    cloud_calls = sum(r["meter"]["cloud_calls"] for r in rows)
    lines += ["", "- Routed to the expected place: **%d of %d**" % (right, len(rows)),
              "- Answered on the device: **%d of %d** (%.0f%%)" % (on_device, len(rows), 100.0 * on_device / len(rows)),
              "- Wrong on-device actions: **%d**; requested reminders missing: %d" % (
                  sum(r["wrong_action"] for r in rows), sum(r["missed_action"] for r in rows)),
              "- Handed up by the device (its own call, or a refused plan): %d" % sum(
                  1 for r in rows if r["first_route"] == "local" and r["final_route"] == "cloud"),
              "- Cloud calls in all (replies, memory updates): %d, against %d for cloud-only replies alone" % (
                  cloud_calls, len(rows)),
              "- Private turns that reached the cloud: %d" % sum(
                  1 for r in rows if r["private"] and r["meter"]["cloud_calls"] + r["meter"]["cloud_embeddings"] > 0)]
    misses = [r for r in rows if not r["right_place"]]
    if misses:
        lines += ["", "Misrouted:"] + ["- %r: expected %s, answered %s (%s)" % (r["prompt"], r["expected"], r["placed"],
                                                                               " -> ".join(r["why"])) for r in misses]
    text = "\n".join(lines)
    (out / ("route-eval-%s.md" % stamp)).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
