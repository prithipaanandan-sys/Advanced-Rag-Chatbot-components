"""FastAPI entrypoint serving templates/index.html, static/style.css, and RAG API.
Chat flow:
  validate -> greeting/small talk? -> load Redis history -> rewrite follow-up
  -> decompose -> HyDE -> hybrid retrieval -> focus -> Ollama -> save to Redis + SQLite
"""
from contextlib import asynccontextmanager
from pathlib import Path
import uuid
import time
from datetime import datetime
import re
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from config import settings
from db import (
    delete_session,
    get_session_messages,
    init_db,
    list_sessions,
    log_chat,
)
from general_convo import general_reply, strip_greeting
from guardrails import check_input, rate_limiter, redact_pii
from ingest import ingest_docs_folder
from pipeline import HYDE_ENABLED, PipelineEngine, _llm, decompose, hyde_text
from pipeline_tracer import start_trace, step, banner, footer
from redis_memory import RedisChatMemory, rewrite_followup
from vector_store import VectorStore
from spell_correct import correct_query

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "templates" / "index.html"
STATIC_DIR = BASE_DIR / "static"

vector_store = VectorStore()
rag_engine = PipelineEngine(vector_store=vector_store)
memory = RedisChatMemory()
_FOLLOWUP = re.compile(r"\b(it|its|this|that|these|those|they|them|their|above|same|previous|more|also|then|he|she)\b", re.I)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ingest_docs_folder(vector_store=vector_store, force=False)
    rag_engine.invalidate_index()
    status = rag_engine.check_ollama()
    if not status["reachable"]:
        print(f"\n[WARN] Ollama not reachable at {settings.ollama_base_url}. Run: ollama serve", flush=True)
    elif not status["model_available"]:
        print(
            f"\n[WARN] Model '{settings.ollama_model}' is not installed. Run: ollama pull {settings.ollama_model}\n"
            f"       Installed models: {status['installed']}",
            flush=True,
        )
    if status["reachable"] and status["model_available"]:
        import threading
        threading.Thread(target=rag_engine.warm_up, daemon=True).start()
    print("\nServer ready! Open: http://127.0.0.1:8000\n", flush=True)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None
    user_id: str = "default_user"


@app.get("/")
def serve_ui():
    return FileResponse(str(INDEX_HTML))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed_chunks": vector_store.count(),
        "memory_backend": memory.backend,
        "reranker": rag_engine.reranker.status,
        "ollama_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        **{f"ollama_{k}": v for k, v in rag_engine.check_ollama().items() if k != "installed"},
    }


@app.post("/chat")
def chat(req: ChatRequest, request: Request) -> dict:
    start_trace()
    banner(req.query)                       # 1) user question
    t0 = time.perf_counter()

   # 2) spell correction (general convo-na spell_correct skip pannidum)
    direct_raw = general_reply(req.query) or general_reply(strip_greeting(req.query))
    if direct_raw is not None:
        clean_query = req.query.strip()
        step("spell_correction", "ok (general)")
    else:
        clean_query, typo_fixes = correct_query(req.query)
        step("spell_correction", f"fixed={typo_fixes}" if typo_fixes else "ok (no typos)")
    # 3) decompose
    is_smalltalk = general_reply(clean_query) is not None or general_reply(strip_greeting(clean_query)) is not None
    subs = [clean_query] if is_smalltalk else decompose(clean_query)
    step("decompose", f"{len(subs)} part(s)")

    # 4) hyde
    hyde = None
    if HYDE_ENABLED and not is_smalltalk and subs:
        hyde = hyde_text(subs[0])
        step("hyde", f"generated {len(hyde)} chars" if hyde else "skipped")
    else:
        step("hyde", "off" if not HYDE_ENABLED else "skipped (general)")

    # 5) ip guardrails (rate limit + input check + PII mask)
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.allow(client_ip):
        step("ip_guardrails", "BLOCKED rate limit")
        footer("Too many messages. Please wait a moment and try again.", "blocked")
        raise HTTPException(status_code=429, detail="Too many messages. Please wait a moment and try again.")
    guard = check_input(clean_query)
    if not guard.ok:
        step("ip_guardrails", f"BLOCKED code={guard.code}")
        footer(guard.reason, "blocked")
        raise HTTPException(status_code=400, detail=guard.reason)
    step("ip_guardrails", f"ok flags={guard.flags}")

    session_id = req.session_id or str(uuid.uuid4())
    user_query = guard.text

    # 6) intent detection
    response = general_reply(user_query) or general_reply(strip_greeting(user_query))
    if response is not None:
        step("intent_detection", "general_convo -> instant reply")
        step("answer", f"mode={response['mode']} chars={len(response['answer'])}")
    else:
        step("intent_detection", "rag_query")
        question = strip_greeting(user_query)
        subs = decompose(question)

        # 7) redis (history + follow-up rewrite)
        if memory.is_empty(session_id):
            memory.seed(session_id, get_session_messages(session_id, req.user_id)[-3:])
        history = memory.format_history(session_id, last_n=2)
        standalone = question
        if history and (len(question.split()) <= 8 or _FOLLOWUP.search(question)):
            standalone = rewrite_followup(question, history, _llm)
        changed = standalone != question
        step("redis", f"backend={memory.backend} rewritten={changed}" + (f" -> {standalone!r}" if changed else ""))
        if changed:
            subs = decompose(standalone)

        # 8-20) cache check -> embed -> vector db -> merge -> reranker -> compress
        #       -> prompt builder -> llm -> judge llm -> op guardrails -> answer -> citations -> cache save
        response = rag_engine.answer(standalone, subs=subs, hyde=hyde)
        if changed:
            response = {**response, "standalone_query": standalone}

    if response.get("mode") not in ("error", "general", "empty", "blocked"):
        memory.add(session_id, "user", user_query)
        memory.add(session_id, "assistant", response["answer"])
    log_chat(
        session_id=session_id,
        user_id=req.user_id,
        query=redact_pii(user_query),
        answer=redact_pii(response["answer"]),
        sources=response["sources"],
        mode=response["mode"],
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    footer(response["answer"], f"{response['mode']} ({elapsed_ms}ms)")

    extra = {"guardrail_flags": guard.flags} if guard.flags else {}
    return {**response, "session_id": session_id, **extra}


@app.get("/sessions/{user_id}")
def sessions(user_id: str) -> dict:
    return {"user_id": user_id, "sessions": list_sessions(user_id)}


@app.get("/sessions/{user_id}/{session_id}")
def session_messages(user_id: str, session_id: str) -> dict:
    return {
        "session_id": session_id,
        "messages": get_session_messages(session_id, user_id),
    }


@app.delete("/sessions/{user_id}/{session_id}")
def remove_session(user_id: str, session_id: str) -> dict:
    delete_session(session_id, user_id)
    memory.clear(session_id)
    return {"deleted": True, "session_id": session_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False, log_level="warning")