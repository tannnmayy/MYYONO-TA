"""Settings, each with a default and an environment override. Keys come from .env (never committed)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _list(name: str, default: str) -> List[str]:
    return [x.strip() for x in os.environ.get(name, default).split(",") if x.strip()]


@dataclass
class Config:
    # Google API keys, one per project: their per-minute limits add up
    keys: List[str] = field(default_factory=lambda: _list("GOOGLE_API_KEYS", os.environ.get("GOOGLE_API_KEY", "")))
    # the models to try, in order. Measured 1 Dec 2026: gemini-3.5-flash-lite gave its first words in ~1.8 s;
    # gemma-4-26b-a4b-it took 9.7-50 s and refused half the calls ("high demand"), so it is the last resort
    models: List[str] = field(default_factory=lambda: _list(
        "LLM_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it"))
    # the conversation sent to the model, word for word, at most this many tokens (estimated);
    # older turns are folded into a running summary
    history_budget_tokens: int = int(os.environ.get("HISTORY_BUDGET_TOKENS", "4000"))
    keep_recent_turns: int = int(os.environ.get("KEEP_RECENT_TURNS", "4"))   # never folded
    first_word_timeout_s: float = float(os.environ.get("FIRST_WORD_TIMEOUT_S", "12"))  # per model attempt
    total_deadline_s: float = float(os.environ.get("TOTAL_DEADLINE_S", "40"))          # all attempts together
    chunk_timeout_s: float = float(os.environ.get("CHUNK_TIMEOUT_S", "20"))            # silence mid-answer
    max_tool_steps: int = 4
    session_idle_s: float = float(os.environ.get("SESSION_IDLE_S", "1800"))           # forgotten after 30 min idle
    log_dir: Path = ROOT / "logs"
    # -- actions (Task 2) --------------------------------------------------------------------------
    # quiet time after the user's last message before a state-changing action may run (DUET's commit hold);
    # longer when their words revise ("actually", "no wait") or trail off ("and...")
    hold_s: float = float(os.environ.get("HOLD_S", "1.2"))
    revising_hold_s: float = float(os.environ.get("REVISING_HOLD_S", "2.0"))
    dangling_hold_s: float = float(os.environ.get("DANGLING_HOLD_S", "2.5"))
    # typing or speaking pauses actions; without a fresh sign of it for this long, it is over
    activity_timeout_s: float = float(os.environ.get("ACTIVITY_TIMEOUT_S", "4"))
    activity_max_s: float = float(os.environ.get("ACTIVITY_MAX_S", "20"))
    # an action with no reply after this long has an unknown outcome
    action_timeout_s: float = float(os.environ.get("ACTION_TIMEOUT_S", "6"))
    db_path: Path = Path(os.environ.get("DB_PATH", str(ROOT / "data" / "actions.db")))
    # -- memory (Task 3) ---------------------------------------------------------------------------
    memory_db_path: Path = Path(os.environ.get("MEMORY_DB_PATH", str(ROOT / "data" / "memory.db")))
    # -- hybrid routing (Task 4) -------------------------------------------------------------------
    # the on-device model: any OpenAI-compatible server (llama.cpp's llama-server, Ollama, LM Studio)
    local_base_url: str = os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8081/v1")
    # Qwen3-4B (Q8, 4.3 GB): measured 2 Dec 2026, it chose the right tool with clean arguments for every reminder;
    # Qwen3-1.7B copied prompt examples, echoed the user and wrote malformed tool calls
    local_model: str = os.environ.get("LOCAL_MODEL", "qwen3-4b")
    local_timeout_s: float = float(os.environ.get("LOCAL_TIMEOUT_S", "4"))
    # after the cloud fails to answer, route around it for this long before trying again
    cloud_cooldown_s: float = float(os.environ.get("CLOUD_COOLDOWN_S", "20"))


CONFIG = Config()
