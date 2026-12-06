"""Automatic, zero-hardcode spell correction (~1-2ms).

Learns vocabulary dynamically from:
1. All documents in `settings.docs_dir` (.md, .txt, .csv, .pdf via chunker.load_file_pages)
2. Optional `pyspellchecker` (if installed) for general English words not in docs/

Also splits accidentally joined words (e.g. "whatis" -> "what is", "jsrsfee" -> "jsrs fee").
"""
import difflib
from pathlib import Path
import re
from typing import Dict, Set, Tuple

from chunker import load_file_pages
from config import settings

try:
    from spellchecker import SpellChecker  # optional: pip install pyspellchecker
    _EN_SPELL = SpellChecker()
except Exception:
    _EN_SPELL = None

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_VOCAB_CACHE: Set[str] | None = None


def _load_dynamic_vocab() -> Set[str]:
    """Build vocabulary automatically from every file in docs/ (no hardcoded word list)."""
    global _VOCAB_CACHE
    if _VOCAB_CACHE is not None:
        return _VOCAB_CACHE

    vocab: Set[str] = set()
    docs_path = Path(settings.docs_dir)
    files = [docs_path] if docs_path.is_file() else (list(docs_path.rglob("*")) if docs_path.exists() else [])

    for f in files:
        if not f.is_file() or f.suffix.lower() not in {".md", ".txt", ".csv", ".pdf"}:
            continue
        try:
            for _page, text in load_file_pages(str(f)):
                for tok in _TOKEN_RE.findall(text.lower()):
                    if len(tok) >= 2 and not tok.isdigit():
                        vocab.add(tok)
        except Exception as exc:
            print(f"[SPELL] skipped {f.name}: {exc}", flush=True)

    _VOCAB_CACHE = vocab
    return vocab


def invalidate_vocab() -> None:
    """Call after new documents are ingested so spell_correct picks up new words."""
    global _VOCAB_CACHE
    _VOCAB_CACHE = None


def _try_split(low: str, vocab: Set[str]) -> str | None:
    """Split accidentally joined words like 'whatis' or 'jsrsfee' if both parts exist in vocab."""
    if len(low) < 5:
        return None
    for i in range(2, len(low) - 1):
        left, right = low[:i], low[i:]
        if left in vocab and right in vocab and len(left) >= 2 and len(right) >= 2:
            return f"{left} {right}"
    return None


def correct_query(query: str) -> Tuple[str, Dict[str, str]]:
    """Return (corrected_query, {typo: fixed}) using dynamic docs/ vocabulary."""
    text = (query or "").strip()
    if not text:
        return text, {}

    vocab = _load_dynamic_vocab()
    changes: Dict[str, str] = {}

    def _replace(match: re.Match) -> str:
        word = match.group(0)
        low = word.lower()
        if len(low) <= 2 or low.isdigit() or low in vocab:
            return word

        # 1) Try splitting joined words ("jsrsfee" -> "jsrs fee")
        split_fix = _try_split(low, vocab)
        if split_fix:
            changes[word] = split_fix
            return split_fix

        # 2) Fuzzy match against dynamic docs/ vocabulary
        cutoff = 0.72 if len(low) <= 4 else 0.78
        candidates = [v for v in vocab if abs(len(v) - len(low)) <= 2]
        matches = difflib.get_close_matches(low, candidates, n=1, cutoff=cutoff)
        fixed = matches[0] if matches else ""

        # 3) Fallback to general English dictionary if pyspellchecker is installed
        if not fixed and _EN_SPELL is not None and low not in _EN_SPELL:
            cand = _EN_SPELL.correction(low)
            if cand and cand != low:
                fixed = cand

        if not fixed:
            return word

        if word.isupper():
            fixed = fixed.upper()
        elif word[0].isupper():
            fixed = fixed.capitalize()

        if fixed != word:
            changes[word] = fixed
        return fixed

    corrected = _TOKEN_RE.sub(_replace, text)
    return corrected, changes