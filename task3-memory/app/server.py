"""The web server: the chat page, one WebSocket per browser tab, and a read-only session view for tests.

Why a WebSocket: the user's Stop, new message or voice barge-in must reach the server *while* the reply is still
streaming down. One connection carries both directions, in order.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import CONFIG, ROOT
from .conversation import Sessions
from .llm import LLM
from .memory import MemoryStore
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

WEB = ROOT / "web"
app = FastAPI(title="Task 3: context and memory")
app.mount("/static", StaticFiles(directory=WEB), name="static")
sessions = Sessions(LLM(CONFIG), Store(CONFIG.db_path), MemoryStore(CONFIG.memory_db_path), CONFIG)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "models": CONFIG.models, "keys": len(CONFIG.keys),
            "history_budget_tokens": CONFIG.history_budget_tokens, "sessions": len(sessions.items),
            "hold_s": CONFIG.hold_s, "action_timeout_s": CONFIG.action_timeout_s, "db": str(CONFIG.db_path)}


@app.get("/api/session/{sid}")
async def session_view(sid: str) -> dict:
    """What the server holds for one conversation (the tests read it; nothing here can change it)."""
    s = sessions.items.get(sid)
    if s is None:
        raise HTTPException(404, "no such session")
    return s.snapshot()


@app.websocket("/ws")
async def chat(socket: WebSocket) -> None:
    await socket.accept()
    hello = await socket.receive_json()                  # {"type": "hello", "session": <id or null>}
    s = sessions.get(hello.get("session"), str(hello.get("user") or "") or None)
    old, s.socket = s.socket, socket                     # the newest tab takes over the conversation
    if old is not None:
        try:
            await old.close()
        except Exception:
            pass
    await socket.send_json({"type": "welcome", **s.snapshot()})
    try:
        while True:
            msg = await socket.receive_json()
            kind = msg.get("type")
            if kind == "message":
                await s.user_message(str(msg.get("text", "")))
            elif kind == "stop":
                await s.stop()
            elif kind == "interrupt":
                await s.interrupt(msg.get("turn"), msg.get("heard"))
            elif kind == "retry":
                await s.retry()
            elif kind == "activity":                     # typing or speaking: pauses actions
                s.activity(bool(msg.get("on")), str(msg.get("source", "")))
            elif kind == "drill":                        # fault switches, for demos and tests
                await s.drill(msg)
            elif kind == "memory_delete":                # the user's own delete button
                await s.forget_by_id(msg.get("id"))
    except WebSocketDisconnect:
        pass
    finally:
        await s.detach(socket)
