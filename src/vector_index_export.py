"""Exports the local ChromaDB collection to a small, immutable, read-only
JSON vector index (chunk text + metadata + precomputed embedding) that the
serverless API can load without chromadb's heavy transitive dependencies.

`NumpyPolicyIndex` re-implements retrieval (cosine similarity - trivial
since embeddings are already L2-normalized, so similarity is a dot product)
and the same answer-composition logic as `PolicyRAG`, so parity between the
two is enforced by `tests/test_rag_parity.py` rather than assumed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import EMBED_MODEL_NAME, VECTOR_INDEX_EXPORT
from src.local_embedder import LocalEmbedder, ModelUnavailableError
from src.rag_answer_composer import compose_answer


def export_index(rag, path: Path = VECTOR_INDEX_EXPORT) -> dict:
    got = rag.collection.get(include=["embeddings", "documents", "metadatas"])
    chunks = []
    for chunk_id, embedding, text, meta in zip(
        got["ids"], got["embeddings"], got["documents"], got["metadatas"]
    ):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source": meta.get("source"),
                "text": text,
                "kind": meta.get("kind"),
                "line_start": meta.get("line_start"),
                "line_end": meta.get("line_end"),
                "embedding": [round(float(x), 8) for x in embedding],
            }
        )
    export = {
        "embed_model": EMBED_MODEL_NAME,
        "embedding_dim": len(chunks[0]["embedding"]) if chunks else 0,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export, indent=2), encoding="utf-8")
    return export


class NumpyPolicyIndex:
    """Serverless-compatible mirror of PolicyRAG backed by a frozen exported
    index + a chromadb-free local embedder, instead of a live ChromaDB."""

    def __init__(self, index_path: Path = VECTOR_INDEX_EXPORT):
        self.index_path = index_path
        data = json.loads(index_path.read_text(encoding="utf-8"))
        self.chunks = data["chunks"]
        self.matrix = (
            np.array([c["embedding"] for c in self.chunks], dtype=np.float32)
            if self.chunks
            else np.zeros((0, 384), dtype=np.float32)
        )
        self.embedder = LocalEmbedder()
        self._unavailable = False

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        top_k = max(1, min(int(top_k), len(self.chunks) or 1))
        if not query or not query.strip() or len(self.chunks) == 0:
            return []
        try:
            q_emb = self.embedder.embed_one(query)
        except ModelUnavailableError:
            self._unavailable = True
            return []
        sims = (
            self.matrix @ q_emb
        )  # both L2-normalized -> dot product == cosine similarity
        order = np.argsort(-sims)[:top_k]
        hits = []
        for idx in order:
            c = self.chunks[int(idx)]
            hits.append(
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "text": c["text"],
                    "kind": c["kind"],
                    "line_start": c["line_start"],
                    "line_end": c["line_end"],
                    "score": round(float(sims[idx]), 4),
                }
            )
        return hits

    @property
    def embedding_service_unavailable(self) -> bool:
        return self._unavailable

    def answer(self, query: str, top_k: int = 4) -> dict:
        result = compose_answer(
            query, self.retrieve, is_empty=(len(self.chunks) == 0), top_k=top_k
        )
        if self._unavailable:
            return {
                "answer": "The embedding service is temporarily unavailable, so this question cannot be answered from evidence right now. Please try again shortly.",
                "citations": [],
                "sufficient": False,
                "evidence": [],
                "injection_flags": result.get("injection_flags", []),
                "method": "embedding_service_unavailable",
            }
        return result
