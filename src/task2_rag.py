"""Task 2: evidence-grounded policy RAG (local ChromaDB-backed).

Pipeline: chunk the six .txt policy documents at paragraph/clause boundaries
(src/rag_chunking.py) -> embed with a genuine local sentence-embedding model
(chromadb's bundled ONNXMiniLM_L6_V2 - a pinned ONNX export of
sentence-transformers/all-MiniLM-L6-v2, not TF-IDF/BM25) -> persist in
ChromaDB -> retrieve top-k by cosine similarity -> compose a deterministic,
evidence-grounded answer with visible citations, or abstain
(src/rag_answer_composer.py, shared with the serverless numpy backend in
src/vector_index_export.py so the two cannot silently drift apart).

No OpenAI key is required for the default path.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from src.config import (
    EMBED_MODEL_NAME,
    KB_DIR,
    RAG_TOP_K_DEFAULT,
    RAG_TOP_K_MAX,
    VECTOR_DB_DIR,
)
from src.rag_answer_composer import compose_answer
from src.rag_chunking import chunk_corpus, corpus_fingerprint

COLLECTION_NAME = "company_knowledge_base"
MAX_CHUNK_CHARS = 500


class PolicyRAG:
    def __init__(
        self,
        kb_dir: Path = KB_DIR,
        persist_dir: Path = VECTOR_DB_DIR,
        max_chunk_chars: int = MAX_CHUNK_CHARS,
    ):
        self.kb_dir = kb_dir
        self.persist_dir = persist_dir
        self.max_chunk_chars = max_chunk_chars
        persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self._sync_index()

    # -- indexing --------------------------------------------------------
    def _manifest_path(self) -> Path:
        return self.persist_dir / "manifest.json"

    def _current_manifest(self) -> dict:
        return {
            "fingerprint": corpus_fingerprint(self.kb_dir),
            "max_chunk_chars": self.max_chunk_chars,
            "embed_model": EMBED_MODEL_NAME,
            "collection": COLLECTION_NAME,
        }

    def _sync_index(self) -> None:
        current = self._current_manifest()
        manifest_path = self._manifest_path()
        stored = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else None
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        needs_rebuild = stored != current
        if needs_rebuild:
            try:
                self.client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            chunks = chunk_corpus(self.kb_dir, self.max_chunk_chars)
            if chunks:
                self.collection.add(
                    ids=[c.chunk_id for c in chunks],
                    documents=[c.text for c in chunks],
                    metadatas=[c.to_metadata() for c in chunks],
                )
            manifest_path.write_text(json.dumps(current, indent=2), encoding="utf-8")

        self.chunks = {
            c.chunk_id: c for c in chunk_corpus(self.kb_dir, self.max_chunk_chars)
        }

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, query: str, top_k: int = RAG_TOP_K_DEFAULT) -> list[dict]:
        top_k = max(1, min(int(top_k), RAG_TOP_K_MAX))
        if self.collection.count() == 0 or not query or not query.strip():
            return []
        res = self.collection.query(
            query_texts=[query], n_results=min(top_k, self.collection.count())
        )
        hits = []
        for doc, meta, dist, chunk_id in zip(
            res.get("documents", [[]])[0],
            res.get("metadatas", [[]])[0],
            res.get("distances", [[]])[0],
            res.get("ids", [[]])[0],
        ):
            similarity = max(0.0, min(1.0, 1.0 - dist))
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "source": meta.get("source", "unknown"),
                    "text": doc,
                    "kind": meta.get("kind", "prose"),
                    "line_start": meta.get("line_start"),
                    "line_end": meta.get("line_end"),
                    "score": round(similarity, 4),
                }
            )
        return hits

    # -- answer composition --------------------------------------------
    def answer(self, query: str, top_k: int = RAG_TOP_K_DEFAULT) -> dict:
        return compose_answer(
            query, self.retrieve, is_empty=(self.collection.count() == 0), top_k=top_k
        )
