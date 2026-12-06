"""Persistent ChromaDB vector store component."""
from typing import Any, Dict, List
import chromadb

from chunker import DocumentChunk
from config import settings
from embedder import Embedder


class VectorStore:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [
            {
                "source": c.source,
                "page": c.page,
                "section": c.section,
                "section_id": c.section_id,
                "idx": c.idx,
                "topic": c.topic,
            }
            for c in chunks
        ]
        embeddings = self.embedder.embed_texts(docs)

        self.collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=embeddings,
        )
        return len(chunks)

    @staticmethod
    def _item(cid: str, doc: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        meta = meta or {}
        return {
            "id": cid,
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", 1),
            "section": meta.get("section", ""),
            "section_id": meta.get("section_id", cid),
            "idx": meta.get("idx", 0),
            "topic": meta.get("topic", ""),
        }

    def search(self, query: str, top_k: int | None = None, topic: str | None = None) -> List[Dict[str, Any]]:
        k = top_k or settings.top_k
        total = self.collection.count()
        if total == 0:
            return []

        q_vec = self.embedder.embed_query(query)
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=min(k, total),
            where={"topic": topic} if topic else None,
            include=["documents", "metadatas", "distances"],
        )

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        hits: List[Dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            item = self._item(cid, doc, meta)
            item["score"] = round(1.0 - float(dist), 4)
            hits.append(item)
        return hits

    def get_all_documents(self) -> List[Dict[str, Any]]:
        if self.collection.count() == 0:
            return []
        res = self.collection.get(include=["documents", "metadatas"])
        return [
            self._item(cid, doc, meta)
            for cid, doc, meta in zip(
                res.get("ids", []), res.get("documents", []), res.get("metadatas", [])
            )
        ]

    def delete_by_source(self, source_name: str) -> None:
        self.collection.delete(where={"source": source_name})

    def count(self) -> int:
        return self.collection.count()
