"""Centralized configuration for the local Ollama RAG KB Chatbot."""
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Ollama RAG KB Chatbot")
    company_name: str = os.getenv("COMPANY_NAME", "JSRS")

    # Local Ollama settings (no API key required)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "300"))
    
    # Ollama's default context is only 2048 tokens -> the prompt gets silently
    # truncated and steps are lost. 8192 is safe for llama3.1:8b.
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "6144"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "1200"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))

    # Document path: folder (./docs) OR single file (./docs/jsrs.md)
    docs_dir: str = os.getenv("DOCS_DIR", "./docs")

    # Chunking & Embedding settings
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Vector DB / retrieval settings
    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma_db")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "kb_docs")
    top_k: int = int(os.getenv("TOP_K", "6"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))
    min_vector_score: float = float(os.getenv("MIN_VECTOR_SCORE", "0.25"))

    # Semantic Cache settings
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    cache_similarity_threshold: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.97"))

    # SQLite DB path
    sqlite_path: str = os.getenv("SQLITE_PATH", "./kb_chatbot.db")


settings = Settings()
