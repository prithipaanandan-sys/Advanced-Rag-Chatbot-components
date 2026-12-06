"""Query pre-processing steps: 1) decompose  2) HyDE.

Both functions get an `llm` callable (RAGEngine._call_ollama) so this file has
no dependency on rag.py.
"""
import json
import re
from typing import Callable, List

from config import settings

_Q_SPLIT = re.compile(r"\?+\s*|\n+|;\s*")
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
_JOINERS = re.compile(r"\b(?:and also|also tell me|and then|then tell me|plus)\b", re.I)


def decompose_rule(query: str, max_parts: int = 4) -> List[str]:
    parts: List[str] = []
    for chunk in _Q_SPLIT.split(query or ""):
        chunk = _BULLET.sub("", chunk).strip(" ,.")
        for piece in _JOINERS.split(chunk):
            piece = piece.strip(" ,.")
            if re.search(r"[a-z0-9]{2,}", piece.lower()):
                parts.append(piece)
    if len(parts) <= 1:
        return [(query or "").strip()]
    return parts[:max_parts]


def decompose(query: str, llm: Callable[..., str]) -> List[str]:
    mode = settings.decompose_mode.lower()
    if mode == "off":
        return [query.strip()]
    parts = decompose_rule(query, settings.max_sub_questions)
    if mode == "llm" and len(parts) == 1 and len(query.split()) >= 14:
        try:
            raw = llm(
                "You split a user message into independent questions. Rewrite each so it is "
                "complete and makes sense alone (no pronouns, no missing subject). "
                "Return ONLY a JSON array of strings. If it is already one question, return a 1-item array.",
                query,
                model=settings.aux_model or None, num_predict=200, temperature=0.0, num_ctx=2048,
            )
            m = re.search(r"\[.*\]", raw, re.S)
            arr = [str(x).strip() for x in json.loads(m.group(0))] if m else []
            arr = [x for x in arr if x]
            if arr:
                return arr[: settings.max_sub_questions]
        except Exception as exc:
            print(f"[RAG] decompose(llm) skipped: {exc}", flush=True)
    return parts


def hyde_text(question: str, llm: Callable[..., str]) -> str | None:
    if not settings.hyde_enabled:
        return None
    try:
        text = llm(
            "You write short passages for a software user guide.",
            f"Write a short passage (3-4 sentences, max 70 words) from the {settings.company_name} "
            "user guide that answers the question below. Use the style of a help manual and the "
            "screen, role, button and status names you expect to appear. Output the passage only.\n\n"
            f"Question: {question}",
            model=settings.aux_model or None, num_predict=120, temperature=0.3, num_ctx=2048,
        )
        return text.strip() or None
    except Exception as exc:
        print(f"[RAG] HyDE skipped: {exc}", flush=True)
        return None