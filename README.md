# Local Ollama RAG KB Chatbot (llama3.1:8b)

## Run
```bash
ollama pull llama3.1:8b
pip install -r requirements.txt
copy .env.example .env      # IMPORTANT: use the NEW .env.example (model = llama3.1:8b)
# put jsrs.md inside the docs/ folder
py app.py
```
Files are re-indexed automatically when their content or the chunker changes.
To force a full re-index: delete `chroma_db/` and `kb_chatbot.db`, then run `py ingest.py`.

## What changed
- `chunker.py` — keeps headings/steps/bullets, one chunk per heading section, each chunk starts with its heading path
- `rag.py` — vector + BM25 hybrid, comparison (`X vs Y`) split search, whole-section context (no missing steps), strict point-by-point prompt, clear errors (no raw chunk dump)
- `cache.py` — only caches good LLM answers; key-term check
- `ingest.py` / `db.py` — hash-based re-indexing
- `index.html` / `style.css` — renders **bold**, bullets, numbered steps
