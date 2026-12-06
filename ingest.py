"""Code-based document ingestion from a folder OR a single file path.

A file is (re)indexed automatically when its content changes OR when the
chunking settings / chunker version change, so old bad chunks never linger.
"""
import hashlib
from pathlib import Path
from typing import List

from chunker import CHUNKER_VERSION, process_document
from config import settings
from db import get_indexed_hashes, init_db, record_document
from vector_store import VectorStore

SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".csv"}


def _fingerprint(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes())
    h.update(f"|v{CHUNKER_VERSION}|{settings.chunk_size}|{settings.chunk_overlap}".encode())
    return h.hexdigest()


def ingest_docs_folder(
    vector_store: VectorStore | None = None,
    force: bool = False,
) -> List[dict]:
    """Scan settings.docs_dir (folder or single file) and index into ChromaDB."""
    init_db()
    docs_path = Path(settings.docs_dir)
    if docs_path.is_file():
        files_to_scan = [docs_path]
    else:
        docs_path.mkdir(parents=True, exist_ok=True)
        files_to_scan = sorted(docs_path.iterdir())

    store = vector_store or VectorStore()
    known = {} if force else get_indexed_hashes()
    results: List[dict] = []

    for file_path in files_to_scan:
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTS:
            continue

        fp = _fingerprint(file_path)
        if known.get(file_path.name) == fp:
            continue  # unchanged

        store.delete_by_source(file_path.name)  # remove stale chunks
        chunks = process_document(
            str(file_path),
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        added = store.add_chunks(chunks)
        record_document(file_path.name, added, fp)
        results.append({"filename": file_path.name, "chunks_indexed": added})

    return results


if __name__ == "__main__":
    summary = ingest_docs_folder(force=True)
    if not summary:
        print(f"No supported documents found in {settings.docs_dir}")
    else:
        for item in summary:
            print(f"Indexed {item['filename']}: {item['chunks_indexed']} chunks")
