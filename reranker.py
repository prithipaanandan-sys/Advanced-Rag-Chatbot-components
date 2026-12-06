"""Reranker: a cross-encoder reads (question, chunk) TOGETHER and gives a much more
accurate relevance score than the fast vector / BM25 search.

* Runs locally with sentence-transformers (already in requirements.txt).
* The model is downloaded once (~90 MB) the first time it is used.
* If it cannot load (offline, etc.) the pipeline skips this step and keeps working.
"""
import math
import os
import threading
from typing import Any, Dict, List

RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))

class Reranker:
    def __init__(self) -> None:
        self.model = None
        self.reason = "off (RERANK_ENABLED=false)" if not RERANK_ENABLED else "not loaded yet"
        self._tried = not RERANK_ENABLED
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            if self._tried:
                return self.model is not None
            self._tried = True
            try:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(RERANK_MODEL, max_length=512)
                self.reason = "ready"
                print(f"[RERANK] loaded {RERANK_MODEL}", flush=True)
            except Exception as exc:
                self.model = None
                self.reason = f"load failed: {exc}"
                print(f"[RERANK] disabled -> {exc}", flush=True)
        return self.model is not None

    @property
    def ready(self) -> bool:
        return self.load()

    @property
    def status(self) -> str:
        return "ready" if self.model is not None else self.reason

    def score(self, query: str, texts: List[str]) -> List[float]:
        """Relevance 0..1 for each text (higher = more relevant)."""
        preds = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        vals = [float(x) for x in preds]
        if any(v < 0.0 or v > 1.0 for v in vals):       # raw logits -> probability
            vals = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, v)))) for v in vals]
        return vals


reranker = Reranker()


def rerank_chunks(
    subs: List[str],
    chunks: List[Dict[str, Any]],
    top_n: int = 6,
) -> List[Dict[str, Any]]:
    """Score candidate chunks with the cross-encoder and return top_n sorted."""
    if not chunks:
        return []
    candidates = chunks[: max(top_n, RERANK_CANDIDATES)]
    if not reranker.ready or not subs:
        out = [{**c, "rerank_score": round(float(c.get("score", 0.0) or 0.0), 4)} for c in candidates]
        return out[:top_n]

    texts = [c.get("text", "") for c in candidates]
    best_scores = [0.0] * len(candidates)
    for q in subs:
        q = (q or "").strip()
        if not q:
            continue
        scores = reranker.score(q, texts)
        for i, sc in enumerate(scores):
            if sc > best_scores[i]:
                best_scores[i] = sc

    ranked = sorted(
        ({**c, "rerank_score": round(sc, 4)} for c, sc in zip(candidates, best_scores)),
        key=lambda x: x["rerank_score"],
        reverse=True,
    )
    return ranked[:top_n]

reranker = Reranker()


def rerank_chunks(
    subs: List[str],
    chunks: List[Dict[str, Any]],
    top_n: int = 6,
) -> List[Dict[str, Any]]:
    """Score candidate chunks with the cross-encoder and return top_n sorted."""
    if not chunks:
        return []
    candidates = chunks[: max(top_n, RERANK_CANDIDATES)]
    if not reranker.ready or not subs:
        out = [{**c, "rerank_score": round(float(c.get("score", 0.0) or 0.0), 4)} for c in candidates]
        return out[:top_n]

    texts = [c.get("text", "") for c in candidates]
    best_scores = [0.0] * len(candidates)
    for q in subs:
        q = (q or "").strip()
        if not q:
            continue
        scores = reranker.score(q, texts)
        for i, sc in enumerate(scores):
            if sc > best_scores[i]:
                best_scores[i] = sc

    ranked = sorted(
        ({**c, "rerank_score": round(sc, 4)} for c, sc in zip(candidates, best_scores)),
        key=lambda x: x["rerank_score"],
        reverse=True,
    )
    return ranked[:top_n]