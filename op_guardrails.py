"""Output guardrails + citations used by pipeline.py.
(Your uploaded op_guardrails.py actually contained pipeline code -> circular import.)"""
import re
from typing import Any, Dict, List, Optional

from guardrails import check_output

_NORM = re.compile(r"[\s*_`#>\-•]+|^\d+[.)]\s*")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`#]+", "", s or "")).strip().lower()


def _collapse(lines: List[str]) -> List[str]:
    """Remove a block of lines that is immediately repeated."""
    changed = True
    while changed:
        changed = False
        norm = [_norm(x) for x in lines]
        for i, x in enumerate(norm):
            if not x:
                continue
            for j in range(i + 1, len(lines)):
                if norm[j] == x:
                    blk = norm[i:j]
                    if sum(len(b) for b in blk) >= 20 and norm[j:j + len(blk)] == blk:
                        lines = lines[:j] + lines[j + len(blk):]
                        changed = True
                        break
            if changed:
                break
    return lines


def dedupe_answer(text: str) -> str:
    """Stops the 'answer comes twice' problem: repeated line-blocks and repeated paragraphs."""
    t = (text or "").strip()
    if not t:
        return t
    t = "\n".join(_collapse(t.split("\n")))
    seen, out = set(), []
    for para in re.split(r"\n\s*\n", t):
        key = _norm(para)
        if len(key) > 20 and key in seen:
            continue
        seen.add(key)
        out.append(para.strip("\n"))
    return "\n\n".join(out).strip()


def apply_output_guardrails(
    answer: str,
    verdict: Optional[Dict[str, Any]] = None,
    system_prompt: str = "",
    not_found: str = "",
) -> Dict[str, Any]:
    flags: List[str] = []
    cleaned = dedupe_answer(answer)
    if cleaned != (answer or "").strip():
        flags.append("duplicate_removed")

    if verdict and verdict.get("verdict") == "fail" and verdict.get("score", 5) <= 1 and not_found:
        return {"answer": not_found, "flags": flags + ["judge_rejected"], "blocked": True}

    res = check_output(cleaned, system_prompt)
    if not res.ok:
        return {"answer": not_found or "Sorry, I could not produce a safe answer.",
                "flags": flags + (res.flags or [res.code]), "blocked": True}
    if verdict and verdict.get("verdict") == "fail":
        flags.append("judge_low_score")
    return {"answer": res.text, "flags": flags + res.flags, "blocked": False}


def format_citations(chunks: List[Dict[str, Any]], limit: int = 6) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for c in chunks:
        key = (c.get("source"), c.get("section"))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "source": c.get("source", ""),
            "page": c.get("page"),
            "section": c.get("section", ""),
            "score": round(float(c.get("rerank_score", c.get("score", 0)) or 0), 4),
        })
        if len(out) >= limit:
            break
    return out