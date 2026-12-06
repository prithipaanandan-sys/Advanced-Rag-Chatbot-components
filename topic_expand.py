"""Same-topic section expansion.

Problem: one topic is often split over several sections of the document, e.g.
    1.15 The JSRS-CMS Success Fee in brief            (Amount)
    6.15 The JSRS-CMS Success Fee and invoices        (When, call-off, unpaid ...)
    5.16 JSRS Terms & Conditions and the Success Fee
A short question like "fee structure" only matches 1.15, so the answer is partial.

Fix: take the heading of the BEST hit, and also pull in every other section whose
heading contains ALL of that heading's key words ("success" + "fee").
No LLM, no extra search -> instant.
"""
import re
from typing import Any, Dict, List, Set

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "how", "what",
    "is", "are", "your", "you", "my", "with", "about", "at", "by", "from",
}
# words that appear in many headings and say nothing about the topic
_GENERIC = {
    "jsrs", "cms", "etendering", "brief", "explained", "overview",
    "introduction", "basics", "summary",
}
_NUM_PREFIX = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*")


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def title_terms(section: str) -> Set[str]:
    """'KB > 6. Awards > 6.15 The JSRS-CMS Success Fee and invoices'
    -> {'success', 'fee', 'invoice'}"""
    last = _NUM_PREFIX.sub("", (section or "").split(">")[-1])
    raw = re.findall(r"[a-z0-9]{2,}", last.lower())
    return {_stem(t) for t in raw if t not in _STOP and t not in _GENERIC}


def find_topic_sections(
    top: Dict[str, Any],
    have_section_ids: Set[str],
    docs: List[Dict[str, Any]],
    max_extra: int = 6,
    min_terms: int = 2,
) -> List[Dict[str, Any]]:
    """Pull other sections from the SAME parent topic first, then matching heading terms."""
    top_topic = (top.get("topic") or "").strip().lower()
    want = title_terms(top.get("section", ""))
    found: Dict[str, Dict[str, Any]] = {}

    for d in sorted(docs, key=lambda x: x.get("idx", 0)):
        sid = d["section_id"]
        if sid in have_section_ids or sid in found:
            continue
        d_topic = (d.get("topic") or "").strip().lower()
        if top_topic and d_topic == top_topic:
            found[sid] = d
        elif len(want) >= min_terms and want <= title_terms(d.get("section", "")):
            found[sid] = d
    return list(found.values())[:max_extra]