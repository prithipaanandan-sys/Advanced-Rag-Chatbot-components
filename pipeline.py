"""RAG pipeline:
decompose -> cache_check -> embed -> hybrid search -> merge -> rerank
-> pick FIRST topic only (compressor) -> prompt -> LLM -> de-dup -> (judge) -> op_guardrails
-> citations -> cache_save
"""
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List

import httpx
from reranker import rerank_chunks, reranker
from compressor import select_topics, topics_wanted
from config import settings
from judge import judge_answer
from op_guardrails import apply_output_guardrails, format_citations
from pipeline_tracer import step as trace
from rag import NOT_FOUND, OllamaError, RAGEngine, SYSTEM_PROMPT
from topic_expand import find_topic_sections

DECOMPOSE_MODE = os.getenv("DECOMPOSE_MODE", "rule").lower()      # rule | llm | off
MAX_SUB_QUESTIONS = int(os.getenv("MAX_SUB_QUESTIONS", "4"))
HYDE_ENABLED = os.getenv("HYDE_ENABLED", "false").lower() == "true"
JUDGE_ENABLED = os.getenv("JUDGE_ENABLED", "false").lower() == "true"   # extra LLM call -> slow
AUX_MODEL = os.getenv("AUX_MODEL", "") or settings.ollama_model
TOPIC_EXPAND = os.getenv("TOPIC_EXPAND", "true").lower() == "true"
TOPIC_EXPAND_MAX = int(os.getenv("TOPIC_EXPAND_MAX", "6"))


def _llm(system: str, user: str, num_predict: int = 200, temperature: float = 0.0, **_ignored) -> str:
    """Helper LLM call. num_ctx MUST equal the main call's num_ctx, otherwise Ollama
    reloads the model on every switch (this was the main slowness)."""
    resp = httpx.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
        json={
            "model": AUX_MODEL,
            "stream": False,
            "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_ctx": settings.ollama_num_ctx,
                        "num_predict": num_predict},
        },
        timeout=settings.ollama_timeout,
    )
    resp.raise_for_status()
    return (resp.json().get("message", {}).get("content") or "").strip()


# ---------------- Decompose ----------------
_Q_SPLIT = re.compile(r"\?+\s*|\n+|;\s*")
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
_JOINERS = re.compile(r"\b(?:and also|also tell me|and then|then tell me|plus)\b", re.I)
# NOTE: "difference between" removed -> "difference between A, B" must stay ONE question
_MULTI_LIST_RE = re.compile(r"^(what\s+(?:is|are)|define|explain)\s+(.+)$", re.I)


def decompose_rule(query: str) -> List[str]:
    parts: List[str] = []
    for chunk in _Q_SPLIT.split(query or ""):
        chunk = _BULLET.sub("", chunk).strip(" ,.")
        for piece in _JOINERS.split(chunk):
            piece = piece.strip(" ,.")
            if not re.search(r"[a-z0-9]{2,}", piece.lower()):
                continue
            m = _MULTI_LIST_RE.match(piece)
            if m and "," in m.group(2):
                prefix = m.group(1).strip()
                items = [x.strip(" ,.") for x in re.split(r"\s*,\s*|\s+and\s+", m.group(2)) if x.strip(" ,.")]
                if len(items) >= 2:
                    parts += [f"{prefix} {item}" for item in items]
                    continue
            parts.append(piece)
    if len(parts) <= 1:
        return [(query or "").strip()]
    return parts[:MAX_SUB_QUESTIONS]


def decompose(query: str) -> List[str]:
    if DECOMPOSE_MODE == "off":
        return [query.strip()]
    parts = decompose_rule(query)
    if DECOMPOSE_MODE == "llm" and len(parts) == 1 and len(query.split()) >= 14:
        try:
            raw = _llm("You split a user message into independent questions. Rewrite each so it is "
                       "complete and makes sense alone. Return ONLY a JSON array of strings.", query, 200)
            m = re.search(r"\[.*\]", raw, re.S)
            arr = [str(x).strip() for x in json.loads(m.group(0))] if m else []
            arr = [x for x in arr if x]
            if arr:
                return arr[:MAX_SUB_QUESTIONS]
        except Exception as exc:
            print(f"[PIPELINE] decompose(llm) skipped: {exc}", flush=True)
    return parts


def hyde_text(question: str) -> str | None:
    if not HYDE_ENABLED:
        return None
    try:
        return _llm("You write short passages for a software user guide.",
                    f"Write a short passage (2-3 sentences, max 50 words) from the {settings.company_name} "
                    f"user guide that answers the question below. Output the passage only.\n\nQuestion: {question}",
                    90, 0.3) or None
    except Exception as exc:
        print(f"[PIPELINE] HyDE skipped: {exc}", flush=True)
        return None

def _is_acronym_match(code: str, full: str) -> bool:
    letters = [w[0].lower() for w in re.findall(r"[A-Za-z]+", full)]
    c = code.lower()
    if len(c) >= 2 and all(ch in letters for ch in c):
        return True
    return len(letters) >= 2 and c[0] == letters[0]


def _extract_abbreviations(docs: List[Dict[str, Any]]) -> Dict[str, str]:
    """Automatically learn ACRONYM -> Full Form from all indexed chunks (zero hardcoding)."""
    abbr: Dict[str, str] = {}

    def _add(code: str, full: str) -> None:
        code, full = code.strip(), full.strip()
        if not _is_acronym_match(code, full):
            return
        if code not in abbr or len(full.split()) < len(abbr[code].split()):
            abbr[code] = full

    for d in docs:
        t = d.get("text", "")
        for m in re.finditer(r"([A-Z][A-Za-z0-9&/\- ]{3,50}?)\s*\(([A-Z][A-Z0-9]{1,8})\)", t):
            _add(m.group(2), m.group(1))
        for m in re.finditer(r"\b([A-Z][A-Z0-9]{1,8})\s*\(([A-Z][A-Za-z0-9&/\- ]{3,50}?)\)", t):
            _add(m.group(1), m.group(2))
        for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z][A-Z0-9]{1,8})\s*[-–]\s*([A-Z][A-Za-z0-9\- ]{3,45}?)(?=[\",.\n;\)])", t):
            _add(m.group(1), m.group(2))
    return abbr

# ---------------- Engine ----------------
class PipelineEngine(RAGEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reranker = reranker

    def _exact_cache_get(self, query: str) -> Dict[str, Any] | None:
        self.cache._prune()                      # old code returned EXPIRED entries
        norm = (query or "").strip().lower()
        for entry in getattr(self.cache, "_entries", []):
            if entry.query.strip().lower() == norm:
                cached = dict(entry.response)
                cached["cache_hit"] = True
                cached["cache_score"] = 1.0
                return cached
        return None

    def answer(self, query: str, subs: List[str] | None = None, hyde: str | None = None) -> Dict[str, Any]:
        subs = subs or decompose(query)

        # 8) cache check
        hit = self._exact_cache_get(query)
        if hit:
            trace("cache_check", "HIT (exact)")
            trace("answer", f"mode={hit.get('mode')} chars={len(hit.get('answer', ''))}")
            return hit

        q_vec = self.vector_store.embedder.embed_query(query)
        cached = self.cache.get(q_vec, query)
        trace("cache_check", "HIT (semantic)" if cached else "MISS")
        if cached:
            trace("answer", f"mode={cached.get('mode')} chars={len(cached.get('answer', ''))}")
            return cached

        # 9) embed
        trace("embed", f"dim={len(q_vec)}")

        # 10) vector db
        k = settings.top_k
        if hyde is None and HYDE_ENABLED:
            hyde = hyde_text(subs[0])
        per_sub_hits: List[List[Dict[str, Any]]] = []
        for sq in subs:
            hits = self._search_one(sq, k)
            if hyde and sq == subs[0]:
                fused: Dict[str, float] = defaultdict(float)
                info: Dict[str, Dict[str, Any]] = {}
                for rank, h in enumerate(hits):
                    fused[h["id"]] += 1.0 / (60 + rank)
                    info[h["id"]] = h
                for rank, h in enumerate(self.vector_store.search(f"{sq}\n{hyde}", top_k=k)):
                    if h["score"] >= settings.min_vector_score:
                        fused[h["id"]] += 1.0 / (60 + rank)
                        info.setdefault(h["id"], h)
                ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
                top = ranked[0][1] if ranked else 1.0
                hits = [{**info[cid], "score": round(sc / top, 4)} for cid, sc in ranked[:k]]
            per_sub_hits.append(hits)
        trace("vector_db", f"{len(subs)} search(es) k={k}")

        # 11) merge
        merged: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for rank in range(k):
            for lst in per_sub_hits:
                if rank < len(lst) and lst[rank]["id"] not in seen_ids:
                    seen_ids.add(lst[rank]["id"])
                    merged.append(lst[rank])

        all_docs = self._ensure_index().docs
        if TOPIC_EXPAND and merged:
            have = {s["section_id"] for s in merged}
            extra = find_topic_sections(merged[0], have, all_docs, TOPIC_EXPAND_MAX)
            if extra:
                base_sc = merged[0].get("score", 1.0)
                merged[1:1] = [{**d, "score": round(base_sc * 0.5, 4)} for d in extra]
        trace("merge", f"{len(merged)} unique candidates")
        if not merged:
            trace("answer", "mode=empty")
            return {"answer": NOT_FOUND, "sources": [], "cache_hit": False, "mode": "empty"}

        # 12) reranker
        reranked = rerank_chunks(subs, merged, top_n=max(k * 2, len(subs) * 2))
        if not reranked:
            trace("answer", "mode=empty")
            return {"answer": NOT_FOUND, "sources": [], "cache_hit": False, "mode": "empty"}
        trace("reranker", f"{len(merged)} -> {len(reranked)} best={reranked[0].get('rerank_score')}")

        # 13) compress
        budget = min(settings.max_context_chars, max(2000, settings.ollama_num_ctx * 2))
        compressed, cinfo = select_topics(
            reranked, all_docs, max_chars=budget,
            n_topics=topics_wanted(query, subs),
        )
        trace("compress", f"use={cinfo['topics']} dropped={cinfo['dropped']} chars={cinfo['after_chars']} (budget={budget})")

# 14) prompt builder
        abbr_map = _extract_abbreviations(all_docs)
        q_tokens = {w.upper() for w in re.findall(r"[A-Za-z0-9]{2,8}", query)}
        matched_abbr = [f"- {k}: {v}" for k, v in abbr_map.items() if k in q_tokens]
        abbr_block = ("ABBREVIATIONS:\n" + "\n".join(matched_abbr) + "\n\n") if matched_abbr else ""

        context_block = abbr_block + "\n\n".join(f"-----\n{c['text']}" for c in compressed)        
        multi_hint = ""
        if len(subs) > 1:
            multi_hint = (f"\nAnswer ALL {len(subs)} questions, one bold heading for each: " + ", ".join(subs))
        elif len(compressed) > 1:
            multi_hint = "\nThe CONTEXT has separate topics: answer each topic separately under its own heading."
        user_prompt = (
            f"CONTEXT:\n{context_block}\n-----\n\n"
            f"QUESTION: {query}\n\n"
            "Provide a thorough, detailed, and complete answer using ONLY the exact topic/sub-topic headings and content from the CONTEXT.\n"
            "- Include all relevant details, explanations, roles, conditions, fields, and examples from the CONTEXT so the answer is comprehensive.\n"
            "- Write every heading, paragraph and step exactly ONCE. NEVER repeat or restate the answer.\n"
            "- Keep the steps in the same order as the CONTEXT. Do not skip any step.\n"
            "- Do NOT write any intro line (like 'Here is the explanation...').\n"
            "- Do NOT invent FAQ question headings like 'What is...', 'When is...', 'How to...'.\n"
            "- Use ONLY '- ' for bullet points (never '+') and '1. 2. 3.' for numbered steps.\n"
            "- Bold ONLY the actual topic/sub-topic titles from the CONTEXT."
            "- For any abbreviation or acronym, ALWAYS state its full form/expansion FIRST, then its definition and details.\n"
            "Provide a complete, detailed answer covering EVERY subtopic, definition, type, role, rule, field, status, and step found in the CONTEXT.\n"
            "- NEVER compress or summarize into just 1 or 2 short points. Include ALL relevant content from every section in the CONTEXT.\n"
            f"{multi_hint}"
        )
        system_prompt = SYSTEM_PROMPT.format(company=settings.company_name, not_found=NOT_FOUND)
        trace("prompt_builder", f"~{(len(system_prompt) + len(user_prompt)) // 4} tokens, ctx={settings.ollama_num_ctx}")

        # 15) llm
        try:
            raw_answer = self._postprocess(self._call_ollama(system_prompt, user_prompt))
        except OllamaError as exc:
            trace("llm", f"error: {exc}")
            trace("answer", "mode=error")
            return {"answer": f"⚠️ {exc}", "sources": [], "cache_hit": False, "mode": "error"}
        if not raw_answer:
            trace("llm", "empty response")
            trace("answer", "mode=error")
            return {"answer": "⚠️ The model returned an empty answer. Please ask again.",
                    "sources": [], "cache_hit": False, "mode": "error"}
        trace("llm", f"done {len(raw_answer)} chars")

        # 16) judge llm
        verdict = None
        if JUDGE_ENABLED:
            verdict = judge_answer(query, context_block, raw_answer, llm=_llm)
            trace("judge_llm", f"{verdict['verdict']} score={verdict['score']} {verdict['problem']}")
        else:
            trace("judge_llm", "off")

        # 17) op guardrails
        guarded = apply_output_guardrails(
            raw_answer, verdict,
            system_prompt=system_prompt.replace(NOT_FOUND, ""),
            not_found=NOT_FOUND,
        )
        trace("op_guardrails", f"blocked={guarded['blocked']} flags={guarded['flags']}")

        mode = "blocked" if guarded["blocked"] else f"ollama:{settings.ollama_model}"

        # 18) answer
        trace("answer", f"mode={mode} chars={len(guarded['answer'])}")

        # 19) citations
        citations = [] if guarded["blocked"] else format_citations(compressed, limit=6)
        trace("citations", f"{len(citations)} sources")

        result: Dict[str, Any] = {
            "answer": guarded["answer"],
            "sources": citations,
            "cache_hit": False,
            "mode": mode,
            "sub_questions": subs,
        }

        # 20) cache save
        if not guarded["blocked"] and not guarded["answer"].startswith(NOT_FOUND[:25]):
            self.cache.set(query, q_vec, result)
            trace("cache_save", "stored")
        else:
            trace("cache_save", "skipped")
        return result