"""Redis conversation memory (short-term context for follow-up questions).

- One Redis LIST per session:  chat:{session_id}:messages
- Keeps only the last N messages, and idle sessions expire automatically (TTL).
- If Redis is not installed / not running, it silently falls back to an
  in-memory dict, so the chatbot never crashes (memory is then lost on restart).
- SQLite (db.py) stays the permanent chat log; Redis is only the fast context.
"""
import json
import os
import re
import time
from typing import Any, Callable, Dict, List

try:
    import redis as _redis
except ImportError:  # pip install redis
    _redis = None

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MEMORY_TTL_SECONDS = int(os.getenv("MEMORY_TTL_SECONDS", "86400"))   # 24 h idle expiry
MEMORY_MAX_MESSAGES = int(os.getenv("MEMORY_MAX_MESSAGES", "12"))    # 6 Q&A turns


class RedisChatMemory:
    def __init__(
        self,
        url: str | None = None,
        ttl_seconds: int = MEMORY_TTL_SECONDS,
        max_messages: int = MEMORY_MAX_MESSAGES,
    ):
        self.ttl = ttl_seconds
        self.max_messages = max_messages
        self._local: Dict[str, List[Dict[str, Any]]] = {}   # fallback store
        self.client = None

        if _redis is None:
            print("[MEMORY] 'redis' package not installed -> using in-memory fallback. "
                  "Run: pip install redis", flush=True)
            return
        try:
            client = _redis.Redis.from_url(
                url or REDIS_URL, decode_responses=True, socket_connect_timeout=2, socket_timeout=2
            )
            client.ping()
            self.client = client
            print(f"[MEMORY] Connected to Redis at {url or REDIS_URL}", flush=True)
        except Exception as exc:
            print(f"[MEMORY] Redis not reachable ({exc}) -> using in-memory fallback.", flush=True)

    # ---- info -------------------------------------------------------------
    @property
    def backend(self) -> str:
        return "redis" if self.client is not None else "memory"

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    # ---- write ------------------------------------------------------------
    def add(self, session_id: str, role: str, content: str) -> None:
        msg = {"role": role, "content": content, "ts": time.time()}
        if self.client is not None:
            try:
                key = self._key(session_id)
                pipe = self.client.pipeline()
                pipe.rpush(key, json.dumps(msg))
                pipe.ltrim(key, -self.max_messages, -1)   # drop oldest
                pipe.expire(key, self.ttl)                # refresh idle timer
                pipe.execute()
                return
            except Exception as exc:
                print(f"[MEMORY] Redis write failed ({exc}) -> fallback", flush=True)
        bucket = self._local.setdefault(session_id, [])
        bucket.append(msg)
        del bucket[: -self.max_messages]

    # ---- read -------------------------------------------------------------
    def get(self, session_id: str, last_n: int | None = None) -> List[Dict[str, Any]]:
        n = last_n or self.max_messages
        if self.client is not None:
            try:
                return [json.loads(m) for m in self.client.lrange(self._key(session_id), -n, -1)]
            except Exception as exc:
                print(f"[MEMORY] Redis read failed ({exc}) -> fallback", flush=True)
        return list(self._local.get(session_id, []))[-n:]

    def is_empty(self, session_id: str) -> bool:
        return not self.get(session_id, 1)

    def format_history(self, session_id: str, last_n: int = 2, max_chars: int = 300) -> str:
        """Last few messages as text for a prompt (long answers are trimmed)."""
        lines = []
        for m in self.get(session_id, last_n):
            who = "User" if m["role"] == "user" else "Assistant"
            text = re.sub(r"\s+", " ", m["content"]).strip()
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            lines.append(f"{who}: {text}")
        return "\n".join(lines)

    # ---- maintenance ------------------------------------------------------
    def seed(self, session_id: str, rows: List[Dict[str, Any]]) -> None:
        """Re-fill memory from SQLite rows (db.get_session_messages) after a
        Redis restart / expiry, so an old chat can be continued."""
        for r in rows:
            self.add(session_id, "user", r["query"])
            self.add(session_id, "assistant", r["answer"])

    def clear(self, session_id: str) -> None:
        self._local.pop(session_id, None)
        if self.client is not None:
            try:
                self.client.delete(self._key(session_id))
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Follow-up question rewriting ("what about its approval?" -> standalone)
# --------------------------------------------------------------------------- #
_FOLLOWUP_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|same|above|previous|former|latter)\b"
    r"|^\s*(and|also|then|what about|how about|why|who|where|when)\b",
    re.I,
)

_REWRITE_SYSTEM = (
    "You rewrite a follow-up question into ONE short standalone question. "
    "Replace pronouns like 'it', 'this', or 'that' using ONLY the MOST RECENT topic in the chat history. "
    "NEVER combine or compare with earlier topics unless the user explicitly asks to compare. "
    "If the question is already complete, return it unchanged. Output ONLY the rewritten question, nothing else."
)


def needs_rewrite(query: str) -> bool:
    q = (query or "").strip()
    return bool(_FOLLOWUP_RE.search(q)) or len(q.split()) <= 3


def rewrite_followup(query: str, history: str, llm: Callable[..., str]) -> str:
    """Return a standalone version of `query`. Falls back to the original query
    on any problem, so a failure here can never break the chat."""
    if not history or not needs_rewrite(query):
        return query
    try:
        out = llm(
            _REWRITE_SYSTEM,
            f"Chat history:\n{history}\n\nFollow-up question: {query}\n\nStandalone question:",
            80,
        )
        out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
        out = re.sub(r"^(standalone question|rewritten question)\s*:\s*", "", out, flags=re.I)
        if out and len(out) <= 300:
            return out
    except Exception as exc:
        print(f"[MEMORY] follow-up rewrite skipped: {exc}", flush=True)
    return query