"""SQLite storage component for chat sessions, history, and document metadata."""
import json
import sqlite3
from typing import Any, Dict, List, Set

from config import settings


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.sqlite_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                chunk_count INTEGER NOT NULL,
                content_hash TEXT DEFAULT '',
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # migrate older databases that do not have content_hash yet
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(documents)")}
        if "content_hash" not in cols:
            conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT DEFAULT ''")


def log_chat(
    session_id: str,
    user_id: str,
    query: str,
    answer: str,
    sources: List[Dict[str, Any]],
    mode: str,
) -> None:
    title = (query[:42] + "...") if len(query) > 42 else query
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, user_id, title)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET updated_at = CURRENT_TIMESTAMP
            """,
            (session_id, user_id, title),
        )
        conn.execute(
            """
            INSERT INTO chat_logs (session_id, user_id, query, answer, sources_json, mode)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, user_id, query, answer, json.dumps(sources), mode),
        )


def list_sessions(user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT session_id, title, updated_at
            FROM chat_sessions
            WHERE user_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_session_messages(session_id: str, user_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, query, answer, sources_json, mode, created_at
            FROM chat_logs
            WHERE session_id = ? AND user_id = ?
            ORDER BY id ASC
            """,
            (session_id, user_id),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "query": r["query"],
            "answer": r["answer"],
            "sources": json.loads(r["sources_json"]),
            "mode": r["mode"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def delete_session(session_id: str, user_id: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM chat_logs WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        )
        conn.execute(
            "DELETE FROM chat_sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        )


def record_document(filename: str, chunk_count: int, content_hash: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (filename, chunk_count, content_hash)
            VALUES (?, ?, ?)
            ON CONFLICT(filename) DO UPDATE SET chunk_count = excluded.chunk_count,
                                               content_hash = excluded.content_hash,
                                               uploaded_at = CURRENT_TIMESTAMP
            """,
            (filename, chunk_count, content_hash),
        )


def get_indexed_hashes() -> Dict[str, str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT filename, content_hash FROM documents").fetchall()
    return {r["filename"]: (r["content_hash"] or "") for r in rows}


def get_indexed_filenames() -> Set[str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT filename FROM documents").fetchall()
    return {r["filename"] for r in rows}
