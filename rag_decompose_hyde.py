"""Query pre-processing: the small LLM helper, decompose, and HyDE.
(The engine that uses them is in pipeline.py.)

decompose splits "what is RFQ and how to create it" into separate questions.
hyde writes a short hypothetical answer; it is used ONLY to search better.
"""
import json
import os
import re
from typing import List

import httpx

from config import settings

DECOMPOSE_MODE = os.getenv("DECOMPOSE_MODE", "rule").lower()   # rule | llm | off
MAX_SUB_QUESTIONS = int(os.getenv("MAX_SUB_QUESTIONS", "6"))
HYDE_ENABLED = os.getenv("HYDE_ENABLED", "true").lower() == "true"
AUX_MODEL = os.getenv("AUX_MODEL", "") or settings.ollama_model


def _llm(system: str, user: str, num_predict: int, temperature: float = 0.0,
         num_ctx: int | None = None) -> str:
    """One small Ollama chat call (used by decompose, HyDE, follow-up rewrite, judge).

    When AUX_MODEL is the same model as the answer model, the SAME num_ctx is used.
    (Ollama can reload a model when num_ctx changes between calls, which is slow.)"""
    if num_ctx is None:
        num_ctx = settings.ollama_num_ctx if AUX_MODEL == settings.ollama_model else 2048
    resp = httpx.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
        json={
            "model": AUX_MODEL,
            "stream": False,
            "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return (resp.json().get("message", {}).get("content") or "").strip()


# --------------------------------------------------------------------------- #
# decompose
#   splits on:  "?", new line, ";", "and also / plus", inline "1) ... 2) ...",
#   and "and / , / also / then" followed by a NEW question word (what, how, why ...).
#   "difference between A and B" is NOT split (comparisons are handled in rag.py).
# --------------------------------------------------------------------------- #
_Q_SPLIT = re.compile(r"\?+\s*|\n+|;\s*")
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
_INLINE_NUM = re.compile(r"\s+(?=\d+[.)]\s)")
_JOINERS = re.compile(r"\b(?:and also|also tell me|and then|then tell me|plus)\b", re.I)
_QWORD = (r"(?:what|how|why|when|who|whom|which|where|explain|define|describe|tell|give|"
          r"list|show|can|could|is|are|does|do|did|will|should)")
_AND_NEWQ = re.compile(rf"(?:,\s*(?:and\s+|also\s+|then\s+)?|\s+(?:and|also|then)\s+)(?={_QWORD}\b)", re.I)
_PRONOUN = re.compile(r"\b(it|its|this|that|these|those|they|them|their)\b", re.I)


def decompose_rule(query: str) -> List[str]:
    parts: List[str] = []
    for chunk in _Q_SPLIT.split(query or ""):
        for item in _INLINE_NUM.split(chunk):
            item = _BULLET.sub("", item).strip(" ,.")
            for piece in _JOINERS.split(item):
                for sub in _AND_NEWQ.split(piece):
                    sub = sub.strip(" ,.")
                    if re.search(r"[a-z0-9]{2,}", sub.lower()):
                        parts.append(sub)
    if len(parts) <= 1:
        return [(query or "").strip()]
    return parts[:MAX_SUB_QUESTIONS]


def _needs_llm(query: str, parts: List[str]) -> bool:
    """Ask the LLM only when the rule result is probably incomplete."""
    if DECOMPOSE_MODE != "llm":
        return False
    if len(parts) == 1:                      # long message the rule could not split
        return len(query.split()) >= 14
    # parts that cannot stand alone ("how to create it", "show steps")
    return any(_PRONOUN.search(p) or len(p.split()) <= 2 for p in parts[1:])


def decompose(query: str) -> List[str]:
    if DECOMPOSE_MODE == "off":
        return [query.strip()]
    parts = decompose_rule(query)
    if _needs_llm(query, parts):
        try:
            raw = _llm(
                "You split a user message into independent questions. Rewrite each so it is "
                "complete and makes sense alone (no pronouns, no missing subject). "
                "Return ONLY a JSON array of strings. If it is already one question, return a 1-item array.",
                query, num_predict=300,
            )
            m = re.search(r"\[.*\]", raw, re.S)
            arr = [str(x).strip() for x in json.loads(m.group(0))] if m else []
            arr = [x for x in arr if x]
            if arr:
                return arr[:MAX_SUB_QUESTIONS]
        except Exception as exc:
            print(f"[PIPELINE] decompose(llm) skipped: {exc}", flush=True)
    return parts


# --------------------------------------------------------------------------- #
# HyDE
# --------------------------------------------------------------------------- #
def hyde_text(question: str) -> str | None:
    if not HYDE_ENABLED:
        return None
    try:
        return _llm(
            "You write short passages for a software user guide.",
            f"Write a short passage (3-4 sentences, max 70 words) from the {settings.company_name} "
            "user guide that answers the question below. Use the style of a help manual and the "
            "screen, role, button and status names you expect to appear. Output the passage only.\n\n"
            f"Question: {question}",
            num_predict=120, temperature=0.3,
        ) or None
    except Exception as exc:
        print(f"[PIPELINE] HyDE skipped: {exc}", flush=True)
        return None