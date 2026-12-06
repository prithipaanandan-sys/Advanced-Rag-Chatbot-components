"""General conversation (hi / thanks / bye ...) answered instantly: no embedding, no Ollama.

Message is small talk only if the WHOLE message is made of small-talk pieces:
  "hi" / "ok thanks" / "good morning, how are you?" -> instant reply
  "hello, what is RFQ?" / "help me with RFQ"         -> None (goes to RAG)
"""
import random
import re
from typing import Any, Dict, Optional

from config import settings

MAX_WORDS = 12
_NAME = settings.company_name
_PUNCT = " \t!.?,~&:-)(🙂😊👍🙏"
_TAIL = r"(?=[\s!.?,~&:\-\)\(🙂😊👍🙏]|$)"

GENERAL_CONVO = [
    (r"(hi+|hello+|hey+|hai+|hlo+|helo+|hlw|yo|vanakkam|namaste|welcome+)(\s+(there|team|bot|bro|sir|madam|mam|friend))?",
     [f"Hello! 👋 I'm the {_NAME} assistant. How can I help you today?",
      f"Hi there! Ask me anything about {_NAME}."]),
    (r"(good\s*(morning|mrng|mornin|morn|afternoon|evening|day)|gm)(\s+(sir|madam|mam|team|all|bro))?",
     [f"Good day! 😊 How can I help you with {_NAME}?",
      "Hello! Hope you're doing well. What would you like to know?"]),
    (r"(thanks+|thank\s*(you|u)(\s*(so|very)\s*much)?|thx|ty|tq|tqsm|tyvm|nandri|thanks\s*(a\s*lot|again)|many\s*thanks)"
     r"(\s+for\s+(your\s+)?(help|support))?",
     ["You're welcome! Let me know if you need anything else. 😊",
      "Happy to help! Ask me anything else anytime."]),
    (r"(bye+|goodbye|good\s*bye|see\s*(you|ya)|take\s*care|cya|good\s*night|gn)",
     ["Goodbye! Have a great day! 👋", "Bye! Come back anytime you need help."]),
    (r"(ok+|okay|fine|cool|great|nice|got\s*it|alright|sure|understood|perfect|awesome|seri|yes|yeah|yep|no|nope)",
     ["Great! Anything else I can help with?", "Okay! Feel free to ask more."]),
    (r"(how\s*are\s*you|how\s*r\s*u|how\s*are\s*u|what'?s\s*up|wassup|sup)(\s+doing)?(\s+today)?",
     ["I'm doing great, thanks for asking! How can I help you?"]),
    (r"((i\s*am|i'?m|im)\s*(fine|good|great|ok|okay|doing\s*good)|all\s*good)",
     [f"Glad to hear that! 😊 What would you like to know about {_NAME}?"]),
    (r"(who\s*are\s*you|what\s*are\s*you|what\s*is\s*your\s*name|what'?s\s*your\s*name)",
     [f"I'm the {_NAME} knowledge-base assistant. I answer questions from the "
      f"{_NAME} user guide and remember our conversation, so you can ask follow-ups."]),
    (r"(help|what\s*can\s*you\s*do|how\s*can\s*you\s*help(\s*me)?|can\s*you\s*help(\s*me)?)",
     [f"I can answer questions about {_NAME} (screens, roles, steps, statuses) from the "
      "knowledge base. Try: \"What is RFQ?\" or \"Difference between RFQ and RFT\"."]),
]

_COMPILED = [(re.compile(rf"^(?:{p}){_TAIL}", re.I), r) for p, r in GENERAL_CONVO]

_GREET_PREFIX = re.compile(
    r"^\s*(?:(?:hi+|hello+|hey+|hai+|hlo+|helo+|hlw|yo|vanakkam|namaste|ok|okay|thanks?|thank\s*you|"
    r"good\s*(?:morning|mrng|afternoon|evening))\b[\s,!.:\-]*)+", re.I)

def general_reply(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()
    if not t or len(t.split()) > MAX_WORDS:
        return None
    rest, last = t, None
    while True:
        rest = re.sub(r"^and\s+", "", rest.lstrip(_PUNCT), flags=re.I)
        if not rest:
            break
        for pat, replies in _COMPILED:
            m = pat.match(rest)
            if m:
                last, rest = replies, rest[m.end():]
                break
        else:
            return None            # something that is not small talk -> RAG
    if last is None:
        return None
    return {"answer": random.choice(last), "sources": [], "cache_hit": False, "mode": "general"}


def strip_greeting(text: str) -> str:
    t = (text or "").strip()
    rest = _GREET_PREFIX.sub("", t, count=1).strip()
    return rest if len(rest.split()) >= 2 else t