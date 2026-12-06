import re

TOPICS = {
    "Awards": ["award", "awarded", "awarding"],
    "Projects and tender notices": ["tender notice", "tender", "project"],
    "Obligations and appraisal": ["obligation", "appraisal"],
}


def _strip_num(s: str) -> str:
    """'6.17 Rules and limits' -> 'Rules and limits', '6. Awards' -> 'Awards'"""
    return re.sub(r"^\d+(\.\d+)*\.?\s*", "", s).strip()


def detect_topic(q: str):
    q = q.lower()
    found = [t for t, kws in TOPICS.items() if any(k in q for k in kws)]
    return found[0] if len(found) == 1 else None


def ambiguous_topics(chunks):
    leaf_map = {}
    for c in chunks:
        parts = [p.strip() for p in (c.get("section") or "").split(">")]
        if len(parts) < 2:
            continue
        leaf = _strip_num(parts[-1])
        parent = _strip_num(parts[-2])
        leaf_map.setdefault(leaf, set()).add(parent)
    return {leaf: p for leaf, p in leaf_map.items() if len(p) > 1}