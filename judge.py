"""Judge LLM: a second model call that checks the draft answer against the context.

Returns {"verdict": "pass" | "fail" | "skipped", "score": 1-5, "problem": "..."}.
"skipped" means the judge itself failed (timeout, bad JSON): the answer is kept.
"""
import json
import os
import re
from typing import Any, Callable, Dict

JUDGE_MIN_SCORE = int(os.getenv("JUDGE_MIN_SCORE", "3"))
JUDGE_CONTEXT_CHARS = int(os.getenv("JUDGE_CONTEXT_CHARS", "7000"))

_SYSTEM = (
    "You are a strict fact checker for a knowledge-base chatbot. You get a CONTEXT, a QUESTION "
    "and an ANSWER. Check that every fact in the ANSWER is stated in the CONTEXT, and that the "
    "ANSWER really answers the QUESTION. Reply with ONLY one JSON object: "
    '{"supported": true or false, "score": 1-5, "problem": "short reason, empty if none"}. '
    "score 5 = fully supported and complete, 3 = minor gaps, 1 = invented or wrong."
)


def judge_answer(question: str, context: str, answer: str, llm: Callable[..., str]) -> Dict[str, Any]:
    try:
        raw = llm(
            _SYSTEM,
            f"CONTEXT:\n{context[:JUDGE_CONTEXT_CHARS]}\n\nQUESTION: {question}\n\n"
            f"ANSWER:\n{answer}\n\nJSON:",
            num_predict=90,
        )
        m = re.search(r"\{.*?\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
        supported = data.get("supported")
        if isinstance(supported, str):
            supported = supported.strip().lower() == "true"
        score = int(float(data.get("score", 0)))
        if supported is None or score == 0:
            return {"verdict": "skipped", "score": 0, "problem": "judge gave no usable verdict"}
        verdict = "pass" if (supported and score >= JUDGE_MIN_SCORE) else "fail"
        return {"verdict": verdict, "score": score, "problem": str(data.get("problem", ""))[:160]}
    except Exception as exc:
        return {"verdict": "skipped", "score": 0, "problem": f"judge error: {exc}"}