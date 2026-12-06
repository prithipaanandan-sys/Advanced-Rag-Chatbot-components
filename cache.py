"""Semantic cache component to avoid redundant Ollama calls.

Safer than before: it needs BOTH a high embedding similarity AND the same key
terms, so "RFQ vs RFT" can never be answered with the cached "RFQ vs EOI".
"""
from dataclasses import dataclass
import re
import time
from typing import Any, Dict, List, Optional
import numpy as np

from config import settings

_STOP = {
    "what", "is", "are", "the", "a", "an", "of", "to", "how", "do", "does", "i",
    "in", "for", "and", "or", "me", "about", "tell", "explain", "please", "can",
    "vs", "versus", "between", "difference", "differences", "whats", "my",
}


def _key_terms(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP}


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    response: Dict[str, Any]
    created_at: float


class SemanticCache:
    def __init__(self, ttl_seconds: int | None = None, threshold: float | None = None):
        self.ttl_seconds = ttl_seconds or settings.cache_ttl_seconds
        self.threshold = threshold or settings.cache_similarity_threshold
        self._entries: List[CacheEntry] = []

    def _prune(self) -> None:
        now = time.time()
        self._entries = [e for e in self._entries if (now - e.created_at) < self.ttl_seconds]

    def get(self, query_embedding: List[float], query: str = "") -> Optional[Dict[str, Any]]:
        self._prune()
        if not self._entries:
            return None

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_terms = _key_terms(query)
        best_score = -1.0
        best_entry: Optional[CacheEntry] = None

        for entry in self._entries:
            score = float(np.dot(q_vec, entry.embedding))
            if score <= best_score:
                continue
            if query:
                e_terms = _key_terms(entry.query)
                union = q_terms | e_terms
                if union and len(q_terms & e_terms) / len(union) < 0.6:
                    continue
            best_score = score
            best_entry = entry

        if best_entry and best_score >= self.threshold:
            cached = dict(best_entry.response)
            cached["cache_hit"] = True
            cached["cache_score"] = round(best_score, 4)
            return cached
        return None

    def set(self, query: str, query_embedding: List[float], response: Dict[str, Any]) -> None:
        self._prune()
        self._entries.append(
            CacheEntry(
                query=query,
                embedding=np.asarray(query_embedding, dtype=np.float32),
                response=dict(response),
                created_at=time.time(),
            )
        )

    def clear(self) -> None:
        self._entries.clear()
