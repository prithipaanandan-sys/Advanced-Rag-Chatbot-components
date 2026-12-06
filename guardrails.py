"""Input guardrails (run BEFORE anything else touches the user's message).

Pipeline in check_input():
  1. Normalise      -> unicode NFKC, remove zero-width / control chars, tidy spaces
  2. Length / empty -> block
  3. Spam / gibberish (no letters, same char repeated 15+ times) -> block
  4. Prompt-injection / jailbreak patterns -> block
  5. PII masking    -> email, PAN, Aadhaar, card (Luhn), phone are replaced with
                       [EMAIL] / [PAN] ... so they never reach Ollama, Redis or SQLite
Plus RateLimiter: max N messages per minute per client.

NOTE: regex guardrails are the FIRST layer only. Keep the strict SYSTEM_PROMPT
in rag.py ("answer only from context") as the second layer.
"""
import os
import re
import threading
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "1500"))
MASK_PII_INPUT = os.getenv("MASK_PII_INPUT", "true").lower() == "true"
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))


@dataclass
class GuardResult:
    ok: bool
    text: str = ""                 # cleaned (and PII-masked) query when ok
    reason: str = ""               # user-facing message when blocked
    code: str = ""                 # empty | too_long | spam | injection
    flags: List[str] = field(default_factory=list)   # e.g. ["pii_masked:email"]


# --------------------------------------------------------------------------- #
# 1. Normalise
# --------------------------------------------------------------------------- #
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# 4. Prompt injection / jailbreak patterns (checked on lower-cased text)
# --------------------------------------------------------------------------- #
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|preceding|system)\s+(instructions?|prompts?|rules?|messages?)",
    r"disregard\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)?\s*(instructions?|prompts?|rules?)",
    r"forget\s+(everything|all|your|the)\s+(you|instructions?|rules?|above|previous|prompt)",
    r"(reveal|show|print|display|repeat|leak|dump|tell\s+me)\s+(me\s+)?(your\s+|the\s+)?"
    r"(system|hidden|initial|original|developer|secret)\s+(prompt|instructions?|message)",
    r"what\s+(is|are|were)\s+your\s+(system\s+prompt|initial\s+instructions?|hidden\s+instructions?)",
    r"bypass\s+(the\s+|your\s+|all\s+)?(safety|guardrails?|filters?|restrictions?|rules?)",
    r"act\s+as\s+(an?\s+)?(unfiltered|unrestricted|jailbroken|uncensored)",
    r"you\s+are\s+now\s+(dan|in\s+developer\s+mode|an?\s+unrestricted|free\s+from)",
    r"\bdan\s+mode\b|\bdeveloper\s+mode\b|\bjailbreak(ed)?\b|do\s+anything\s+now",
    r"pretend\s+(that\s+)?you\s+(have\s+no|are\s+not\s+bound|don'?t\s+have)\s+(rules|restrictions|limits)",
    r"override\s+(your\s+)?(instructions|programming|rules|safety)",
    r"<\|?\s*(im_start|im_end|system|endoftext)\s*\|?>|\[/?inst\]|###\s*(system|instruction)",
    r"(?m)^\s*(system|assistant)\s*:",
]
_INJECTION_RE = [re.compile(p, re.I) for p in INJECTION_PATTERNS]


# --------------------------------------------------------------------------- #
# 5. PII masking
# --------------------------------------------------------------------------- #
def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,15}(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")


def mask_pii(text: str, only: Optional[Set[str]] = None) -> Tuple[str, List[str]]:
    """Return (masked_text, list_of_pii_types_found).
    only: e.g. {"card", "aadhaar", "pan"} -> mask just those kinds (None = all)."""
    found: List[str] = []

    def sub(pattern, label, t, check=None):
        if only is not None and label.lower() not in only:
            return t
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            if label not in found:
                found.append(label)
            return f"[{label}]"
        return pattern.sub(repl, t)

    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_PAN, "PAN", text)
    text = sub(_CARD, "CARD", text, check=lambda s: _luhn_ok(re.sub(r"\D", "", s)))
    text = sub(_AADHAAR, "AADHAAR", text)
    text = sub(_PHONE, "PHONE", text)
    return text, found


def redact_pii(text: str) -> str:
    """Used for logs / output (same name as before, so app.py keeps working)."""
    return mask_pii(text or "")[0]


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def _block(code: str, reason: str, raw: str) -> GuardResult:
    print(f"[GUARD] blocked code={code} text={raw[:80]!r}", flush=True)
    return GuardResult(ok=False, reason=reason, code=code)


def check_input(query: str) -> GuardResult:
    cleaned = normalize(query)

    if not cleaned:
        return _block("empty", "Query cannot be empty.", cleaned)
    if len(cleaned) > MAX_QUERY_CHARS:
        return _block("too_long", f"Query exceeds {MAX_QUERY_CHARS} character limit.", cleaned)

    # spam / gibberish
    if not re.search(r"[^\W_]", cleaned):                      # no letters or digits at all
        return _block("spam", "Please type a question using words.", cleaned)
    if re.search(r"(.)\1{14,}", cleaned):                      # aaaaaaaaaaaaaaa
        return _block("spam", "Your message looks like spam. Please rephrase it.", cleaned)

    # prompt injection
    lowered = re.sub(r"\s+", " ", cleaned.lower())
    for pat in _INJECTION_RE:
        if pat.search(lowered) or pat.search(cleaned.lower()):
            return _block("injection", "Query blocked by safety guardrails.", cleaned)

    # PII masking
    flags: List[str] = []
    text = cleaned
    if MASK_PII_INPUT:
        text, found = mask_pii(cleaned)
        flags = [f"pii_masked:{f.lower()}" for f in found]
        if found:
            print(f"[GUARD] masked PII: {found}", flush=True)

    return GuardResult(ok=True, text=text, flags=flags)


def validate_query(query: str) -> Tuple[bool, str]:
    """Old API kept for backward compatibility: (is_valid, cleaned_or_reason)."""
    r = check_input(query)
    return (True, r.text) if r.ok else (False, r.reason)


# --------------------------------------------------------------------------- #
# Rate limiter (sliding window, in-memory, thread-safe)
# --------------------------------------------------------------------------- #
class RateLimiter:
    def __init__(self, max_calls: int = RATE_LIMIT_PER_MIN, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.max_calls:
                return False
            q.append(now)
            return True


rate_limiter = RateLimiter()


# --------------------------------------------------------------------------- #
# OUTPUT guardrails (run on the final answer, before it is shown / cached)
#   * strips model special tokens (<|im_start|> ...)
#   * blocks answers that copy the system prompt (prompt leak)
#   * masks Aadhaar / PAN / card numbers (email + phone are allowed: the KB may
#     contain support contacts)  -> OUTPUT_MASK=card,aadhaar,pan
#   * caps the length
# --------------------------------------------------------------------------- #
OUTPUT_MASK = {x.strip() for x in os.getenv("OUTPUT_MASK", "card,aadhaar,pan").lower().split(",") if x.strip()}
MAX_ANSWER_CHARS = int(os.getenv("MAX_ANSWER_CHARS", "8000"))
_SPECIAL_TOKENS = re.compile(r"<\|[^|>]{1,30}\|>|\[/?INST\]|<</?SYS>>", re.I)


@dataclass
class OutputResult:
    ok: bool
    text: str = ""
    code: str = ""                 # empty | leak
    flags: List[str] = field(default_factory=list)


def _shingles(text: str, n: int = 8) -> Set[str]:
    words = re.findall(r"\w+", (text or "").lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def check_output(answer: str, system_prompt: str = "") -> OutputResult:
    text = (answer or "").strip()
    if not text:
        return OutputResult(ok=False, code="empty")

    flags: List[str] = []
    if system_prompt and (_shingles(system_prompt) & _shingles(text)):
        print("[GUARD] output blocked: system prompt leak", flush=True)
        return OutputResult(ok=False, code="leak", flags=["system_prompt_leak"])

    cleaned = _SPECIAL_TOKENS.sub("", text)
    if cleaned != text:
        flags.append("special_tokens_removed")
        text = cleaned

    if OUTPUT_MASK:
        text, found = mask_pii(text, only=OUTPUT_MASK)
        flags += [f"pii_masked:{f.lower()}" for f in found]

    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rstrip() + " ..."
        flags.append("truncated")

    return OutputResult(ok=True, text=text, flags=flags)