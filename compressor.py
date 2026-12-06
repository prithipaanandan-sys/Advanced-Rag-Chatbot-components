"""Context selection (replaces the old compress()).

RULE: the reranker may return chunks from 3 different topics. We NEVER mix them.
  * chunks are de-duplicated by chunk id
  * topics are ranked by best rerank score -> the FIRST topic wins
  * ALL parts of the winning topic are re-read from the index (so no step is lost),
    sorted in ORIGINAL DOCUMENT ORDER, and overlap / repeated "Section:" lines are removed
  * only comparison ("A vs B") or multi-question queries get 2-3 topics, each kept intact
"""
import re
from typing import Any, Dict, List, Tuple

_CHUNK_NO = re.compile(r"::c(\d+)$")
_COMPARE = re.compile(r"\b(difference|differences|differ|vs|versus|compare|comparison)\b", re.I)


def _clean(text: str) -> str:
    lines = [ln.rstrip() for ln in (text or "").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _cid(c: Dict[str, Any]) -> str:
    return str(c.get("id") or c.get("chunk_id") or hash(c.get("text", "")))


def _score(c: Dict[str, Any]) -> float:
    return float(c.get("rerank_score", c.get("score", 0.0)) or 0.0)


def _part_no(c: Dict[str, Any]) -> int:
    m = _CHUNK_NO.search(_cid(c))
    return int(m.group(1)) if m else int(c.get("idx", 0) or 0)


def _title(c: Dict[str, Any]) -> str:
    return (c.get("section") or "").split(">")[-1].strip()[:42]


def _merge_parts(parts: List[Dict[str, Any]]) -> str:
    """Join the parts of ONE section in order, dropping overlap + repeated headers."""
    out: List[str] = []
    for i, p in enumerate(parts):
        lines = _clean(p.get("text", "")).split("\n")
        if i > 0:
            if lines and lines[0].startswith("Section:"):
                lines = lines[1:]
            k = min(len(out), len(lines))
            while k > 0 and out[-k:] != lines[:k]:   # overlap made by the chunker
                k -= 1
            lines = lines[k:]
        out += lines
    return "\n".join(out).strip()


def topics_wanted(query: str, subs: List[str]) -> int:
    if len(subs) > 1:
        return min(len(subs), 6)
    if _COMPARE.search(query or ""):
        return 2
    return 4


def select_topics(
    chunks: List[Dict[str, Any]],
    all_docs: List[Any],
    max_chars: int,
    n_topics: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    before = sum(len(c.get("text", "")) for c in chunks)
    info: Dict[str, Any] = {"before_chunks": len(chunks), "before_chars": before,
                            "after_chunks": 0, "after_chars": 0, "topics": [], "dropped": []}
    if not chunks:
        return [], info

    uniq: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        k = _cid(c)
        if k not in uniq or _score(c) > _score(uniq[k]):
            uniq[k] = c

    by_sec: Dict[str, List[Dict[str, Any]]] = {}
    for c in uniq.values():
        by_sec.setdefault(c.get("section_id") or _cid(c), []).append(c)

    ranked = sorted(by_sec, key=lambda s: max(_score(x) for x in by_sec[s]), reverse=True)
    keep = ranked[: max(1, n_topics)]

    docs_by_sec: Dict[str, List[Dict[str, Any]]] = {}
    for d in all_docs or []:
        if isinstance(d, dict) and d.get("section_id") in keep:
            docs_by_sec.setdefault(d["section_id"], []).append(d)

    out: List[Dict[str, Any]] = []
    used = 0
    for i, sid in enumerate(keep):
        parts = docs_by_sec.get(sid) or by_sec[sid]
        parts = sorted({_cid(p): p for p in parts}.values(), key=_part_no)
        text = _merge_parts(parts)
        if i > 0 and used + len(text) > max_chars:
            rem = max_chars - used
            if rem < 300:
                break
            text = text[:rem].rsplit("\n", 1)[0].strip() or text[:rem]
        base = max(by_sec[sid], key=_score)
        out.append({**base, "text": text})
        used += len(text)

    chosen = {c.get("section_id") or _cid(c) for c in out}
    info.update(
        after_chunks=len(out), after_chars=used,
        topics=[_title(c) for c in out],
        dropped=[_title(by_sec[s][0]) for s in ranked if s not in chosen],
    )
    return out, info