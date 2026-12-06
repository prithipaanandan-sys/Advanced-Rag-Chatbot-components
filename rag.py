"""Hybrid RAG pipeline: vector + BM25 keyword search, section-aware context,
strict point-by-point prompt for local Ollama (llama3.1:8b)."""
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple
# from decompose_hyde import decompose, hyde_text
import httpx

from cache import SemanticCache
from config import settings
from vector_store import VectorStore

NOT_FOUND = "I could not find this in the knowledge base."

STOPWORDS = {
    "what", "whats", "is", "are", "was", "the", "a", "an", "of", "to", "how", "do",
    "does", "did", "i", "in", "on", "for", "and", "or", "me", "about", "tell",
    "explain", "please", "can", "vs", "versus", "between", "difference",
    "differences", "my", "with", "give", "show", "steps", "step", "process",
    "procedure", "list", "all", "kind", "type", "types", "mean", "meaning",
}


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokens(text: str) -> List[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]{2,}", (text or "").lower())]


def _query_terms(query: str) -> List[str]:
    raw = re.findall(r"[a-z0-9]{2,}", (query or "").lower())
    kept = [_stem(t) for t in raw if t not in STOPWORDS]
    return kept or [_stem(t) for t in raw]


_CMP_PATTERNS = [
    re.compile(r"differences?\s+between\s+(.+?)\s+(?:and|&|vs\.?|versus)\s+(.+)", re.I),
    re.compile(r"compare\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+)", re.I),
    re.compile(r"^(.+?)\s+(?:vs\.?|versus|v/s)\s+(.+)$", re.I),
]


def split_comparison(query: str) -> List[str]:
    """'rfq vs rft ?' -> ['rfq', 'rft'];  [] if it is not a comparison."""
    q = (query or "").strip().rstrip("?.! ")
    for pat in _CMP_PATTERNS:
        m = pat.search(q)
        if m:
            a, b = m.group(1).strip(" ,"), m.group(2).strip(" ,")
            if a and b:
                return [a, b]
    return []


# --------------------------------------------------------------------------- #
# BM25 index over all chunks (exact keyword / acronym matching: RFQ, RFT, EOI)
# --------------------------------------------------------------------------- #
class BM25Index:
    def __init__(self, docs: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tfs: List[Counter] = []
        self.lens: List[int] = []
        df: Counter = Counter()
        for d in docs:
            toks = _tokens(d["text"]) + _tokens(d.get("section", "")) * 2  # heading boost
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            df.update(tf.keys())
        n = max(len(docs), 1)
        self.avgdl = (sum(self.lens) / n) or 1.0
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

        self.by_section: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in docs:
            self.by_section[d["section_id"]].append(d)
        for lst in self.by_section.values():
            lst.sort(key=lambda x: x["idx"])

    def search(self, terms: List[str], k: int) -> List[Tuple[int, float]]:
        scores: List[Tuple[int, float]] = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are the {company} Knowledge Base Assistant.
Answer the user's question using ONLY the CONTEXT given by the user.

CONTENT RULES
1. Give EVERY relevant detail the context has about the question. Never skip a point, step, field, status, condition or role. For a procedure, list ALL steps in the original order and keep the original wording and numbering.
2. Include ONLY what is related to the question. No unrelated topics, no introduction, no conclusion, no opinions, no advice that is not in the context.
3. Never invent anything. Use the exact names of screens, buttons, fields, statuses and roles written in the context. Keep any "(not confirmed)" marker.
4. Do NOT write "Based on...", "According to the context", file names, page numbers or citations like [1]. Never copy the context as one big paragraph.
5. If the context does not contain the answer, reply with exactly: {not_found}

FORMAT RULES (Markdown)
- The answer must come POINT BY POINT. Never write a paragraph.
- If the answer has sub-topics (for example each term in a comparison, each role such as Operator / Contractor / Supplier / Buyer, each stage or each module), write every sub-topic title in **bold** on its own line, and write its details as bullet points ("- ") under it, one complete fact per bullet.
- For steps use a numbered list (1. 2. 3.) under the bold title.
- If there is no sub-topic, give a plain bullet list.
- For comparison questions: first one bold title per item with its bullets (what it is, who uses it, when, steps, fields), then a final **Key differences** title with bullets.
- If a term is an abbreviation or acronym, ALWAYS write its full form/expansion FIRST in the bold heading or first bullet, followed by its definition and details.
FORMAT EXAMPLE (structure only, do not copy the words):
**Topic A**
- first fact
- second fact

**Topic B – Operator**
1. first step
2. second step
"""


class OllamaError(Exception):
    """Readable error shown to the user instead of dumping raw chunks."""


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class RAGEngine:
    def __init__(self, vector_store: VectorStore | None = None, cache: SemanticCache | None = None):
        self.vector_store = vector_store or VectorStore()
        self.cache = cache or SemanticCache()
        self._index: BM25Index | None = None
        self._index_count = -1

    # ---- index -----------------------------------------------------------
    def _ensure_index(self) -> BM25Index:
        count = self.vector_store.count()
        if self._index is None or count != self._index_count:
            self._index = BM25Index(self.vector_store.get_all_documents())
            self._index_count = count
        return self._index

    def invalidate_index(self) -> None:
        self._index = None
        self.cache.clear()

    # ---- retrieval ---------------------------------------------------------
    def _search_one(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Vector + BM25 for one (sub)query, fused with Reciprocal Rank Fusion."""
        index = self._ensure_index()
        fused: Dict[str, float] = defaultdict(float)
        info: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(self.vector_store.search(query, top_k=k)):
            if hit["score"] < settings.min_vector_score:
                continue
            fused[hit["id"]] += 1.0 / (60 + rank)
            info[hit["id"]] = hit

        for rank, (i, _score) in enumerate(index.search(_query_terms(query), k)):
            doc = index.docs[i]
            fused[doc["id"]] += 1.0 / (60 + rank)
            info.setdefault(doc["id"], {**doc, "score": 0.0})

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        top = ranked[0][1] if ranked else 1.0
        return [{**info[cid], "score": round(sc / top, 4)} for cid, sc in ranked[:k]]

    def retrieve(self, query: str, top_k: int | None = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
        """Return (context_chunks_in_doc_order, seed_hits, is_comparison)."""
        k = top_k or settings.top_k
        terms = split_comparison(query)
        subqueries = [query] + terms
        lists = [self._search_one(sq, k) for sq in subqueries]

        total_seeds = k if len(subqueries) == 1 else int(k * 1.5)
        seeds: List[Dict[str, Any]] = []
        seen: set = set()
        for rank in range(k):  # round-robin so each compared item gets coverage
            for lst in lists:
                if rank < len(lst) and lst[rank]["id"] not in seen:
                    seen.add(lst[rank]["id"])
                    seeds.append(lst[rank])
        # drop the generic top-level overview/intro chunk when real topic chunks exist
        specific = [x for x in seeds if not (x["section"] and ">" not in x["section"])]
        seeds = (specific or seeds)[:total_seeds]
        if not seeds:
            return [], [], bool(terms)

        return self._build_context(seeds), seeds, bool(terms)

    def _build_context(self, seeds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add the WHOLE section of each hit (so no step is cut), within budget."""
        index = self._ensure_index()
        budget = settings.max_context_chars
        chosen: Dict[str, Dict[str, Any]] = {}
        used = 0

        for seed in seeds:
            group = index.by_section.get(seed["section_id"]) or [seed]
            new = [d for d in group if d["id"] not in chosen]
            if used + sum(len(d["text"]) for d in new) <= budget:
                for d in new:
                    chosen[d["id"]] = d
                used += sum(len(d["text"]) for d in new)
                continue
            # does not fit: take the hit itself, then its nearest neighbours
            for d in sorted(new, key=lambda d: abs(d["idx"] - seed["idx"])):
                if used + len(d["text"]) > budget:
                    break
                chosen[d["id"]] = d
                used += len(d["text"])

        return sorted(chosen.values(), key=lambda d: (d["source"], d["page"], d["idx"]))

    # ---- generation --------------------------------------------------------
    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": settings.ollama_model,
            "stream": True,  # streaming: timeout only fires if Ollama goes silent
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": settings.ollama_temperature,
                "top_p": 0.9,
                "repeat_penalty": 1.05,
                "num_ctx": settings.ollama_num_ctx,
                "num_predict": settings.ollama_num_predict,
            },
        }
        # read timeout = max wait for the FIRST token (model load + prompt eval)
        timeout = httpx.Timeout(connect=10, read=max(settings.ollama_timeout, 600), write=30, pool=10)
        parts: List[str] = []
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code == 404:
                        raise OllamaError(
                            f"Model '{settings.ollama_model}' is not installed in Ollama. "
                            f"Run: ollama pull {settings.ollama_model}"
                        )
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", "ignore")[:200]
                        raise OllamaError(f"Ollama error {resp.status_code}: {body}")
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        if data.get("error"):
                            raise OllamaError(f"Ollama error: {data['error']}")
                        parts.append(data.get("message", {}).get("content", ""))
                        if data.get("done"):
                            break
        except httpx.ConnectError:
            raise OllamaError(
                f"Cannot connect to Ollama at {settings.ollama_base_url}. "
                "Start it (run `ollama serve`) and try again."
            )
        except httpx.TimeoutException:
            raise OllamaError(
                "Ollama stopped responding. Run `ollama ps` - if it says CPU, the model is too heavy "
                "for this machine; try a smaller model (e.g. llama3.2:3b) or reduce MAX_CONTEXT_CHARS."
            )
        return "".join(parts).strip()

    def warm_up(self) -> None:
        """Load the model into memory at startup so the first question is not slow."""
        try:
            httpx.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                json={"model": settings.ollama_model, "prompt": "hi", "stream": False,
                      "keep_alive": "30m", "options": {"num_predict": 1, "num_ctx": settings.ollama_num_ctx}},
                timeout=600,
            )
        except Exception:
            pass

    @staticmethod
    def _postprocess(text: str) -> str:
        text = text.strip()
        text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text)  # [1] [2,3]
        text = re.sub(
            r"^(?:based on|according to)\s+(?:the\s+)?(?:provided\s+)?(?:context|knowledge base|documents?)[^\n]*\n+",
            "",
            text,
            flags=re.I,
        )
        text = re.sub(r"(?m)^(\s*)[•●▪◦]\s+", r"\1- ", text)  # unicode bullets
        text = re.sub(r"(?m)^(\s*)\*\s+", r"\1- ", text)  # "* item"
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def check_ollama(self) -> Dict[str, Any]:
        """Used at startup / health check to detect a missing model early."""
        try:
            r = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5)
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except Exception:
            return {"reachable": False, "model_available": False, "installed": []}
        want = settings.ollama_model
        ok = any(n == want or n == f"{want}:latest" for n in names)
        return {"reachable": True, "model_available": ok, "installed": names}

    # ---- main entry --------------------------------------------------------
    def answer(self, query: str) -> Dict[str, Any]:
        q_vec = self.vector_store.embedder.embed_query(query)
        cached = self.cache.get(q_vec, query)
        if cached:
            return cached

        chunks, seeds, is_cmp = self.retrieve(query)
        if not chunks:
            return {"answer": NOT_FOUND, "sources": [], "cache_hit": False, "mode": "empty"}

        context_block = "\n\n".join(f"-----\n{c['text']}" for c in chunks)
        hint = (
            "\nThis is a COMPARISON question: explain each item separately and completely "
            "(bold title + bullets / numbered steps), then add **Key differences**."
            if is_cmp
            else ""
        )
        user_prompt = (
            f"CONTEXT:\n{context_block}\n-----\n\n"
            f"QUESTION: {query}\n\n"
            "Answer now in the required format: point by point, bold sub-topic titles with bullet "
            "points under them, every relevant detail and every step, nothing unrelated."
            f"{hint}"
        )
        system_prompt = SYSTEM_PROMPT.format(company=settings.company_name, not_found=NOT_FOUND)

        # sources: unique sections of the best hits
        sources: List[Dict[str, Any]] = []
        seen_src: set = set()
        for s in seeds:
            key = (s["source"], s["section"] or s["page"])
            if key in seen_src:
                continue
            seen_src.add(key)
            sources.append(
                {"source": s["source"], "page": s["page"], "section": s["section"], "score": s["score"]}
            )
        sources = sources[:4]

        mode = f"ollama:{settings.ollama_model}"
        try:
            text = self._postprocess(self._call_ollama(system_prompt, user_prompt))
        except OllamaError as exc:
            print(f"[RAG] Ollama problem: {exc}", flush=True)
            return {"answer": f"⚠️ {exc}", "sources": [], "cache_hit": False, "mode": "error"}
        if not text:
            return {
                "answer": "⚠️ The model returned an empty answer. Please ask again.",
                "sources": [], "cache_hit": False, "mode": "error",
            }

        result = {"answer": text, "sources": sources, "cache_hit": False, "mode": mode}
        if not text.startswith(NOT_FOUND[:25]):  # never cache failures / not-found
            self.cache.set(query, q_vec, result)
        return result
