"""Standalone, chromadb-free re-implementation of chromadb's default
ONNXMiniLM_L6_V2 embedding function (onnxruntime + tokenizers only - no
kubernetes/opentelemetry/posthog/grpc transitive dependencies chromadb pulls
in), used by the serverless API so the Vercel bundle stays small while
producing numerically identical vectors to the local ChromaDB index.

Model: a pinned ONNX export of sentence-transformers/all-MiniLM-L6-v2
(Apache-2.0), distributed by the Chroma project at the URL below. ~90MB.
Not bundled in the repo/ZIP (keeps the submission size reasonable); it is
downloaded once per cold container to MODEL_CACHE_DIR, sha256-verified, and
reused for the lifetime of that container. If the download fails (no
network, blocked egress), `ensure_model()` raises and the API surfaces a
clear "embedding service unavailable" degraded response - it never falls
back to a fabricated answer (see api/index.py and src/task2_rag.py).
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from src.config import IS_SERVERLESS

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_DOWNLOAD_URL = (
    "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
)
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_SEQ_LENGTH = 256


def _default_cache_root() -> Path:
    """Only /tmp is guaranteed writable in a serverless sandbox (Vercel,
    AWS Lambda); Path.home() can point somewhere read-only there, which
    silently breaks model download/caching with no local reproduction of
    the failure. Explicit MODEL_CACHE_DIR always wins; local dev keeps
    reusing the same persistent cache chromadb itself uses."""
    if IS_SERVERLESS:
        return Path(tempfile.gettempdir()) / "chroma" / "onnx_models"
    return Path.home() / ".cache" / "chroma" / "onnx_models"


DEFAULT_CACHE_DIR = (
    Path(os.getenv("MODEL_CACHE_DIR", str(_default_cache_root()))) / MODEL_NAME
)


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


class ModelUnavailableError(RuntimeError):
    """Raised when the embedding model cannot be obtained or loaded.
    Callers MUST surface this as a degraded/insufficient response, never
    fabricate an answer."""


class LocalEmbedder:
    def __init__(
        self, cache_dir: Path = DEFAULT_CACHE_DIR, timeout_seconds: float = 45.0
    ):
        self.cache_dir = cache_dir
        self.extracted_dir = cache_dir / "onnx"
        self.timeout_seconds = timeout_seconds
        self._session = None
        self._tokenizer = None

    def _required_files_present(self) -> bool:
        required = ["model.onnx", "tokenizer.json"]
        return all((self.extracted_dir / f).exists() for f in required)

    def ensure_model(self) -> None:
        if self._required_files_present():
            return
        try:
            import httpx
        except ImportError as e:
            raise ModelUnavailableError(
                "httpx is required to download the embedding model"
            ) from e

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.cache_dir / "onnx.tar.gz"
        try:
            if not (
                archive_path.exists() and _sha256_of_file(archive_path) == MODEL_SHA256
            ):
                with httpx.stream(
                    "GET", MODEL_DOWNLOAD_URL, timeout=self.timeout_seconds
                ) as resp:
                    resp.raise_for_status()
                    with open(archive_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            f.write(chunk)
                if _sha256_of_file(archive_path) != MODEL_SHA256:
                    archive_path.unlink(missing_ok=True)
                    raise ModelUnavailableError(
                        "Downloaded embedding model failed SHA256 verification."
                    )
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=self.cache_dir)
        except ModelUnavailableError:
            raise
        except Exception as e:  # network error, timeout, disk error, etc.
            raise ModelUnavailableError(f"Could not obtain embedding model: {e}") from e

        if not self._required_files_present():
            raise ModelUnavailableError(
                "Embedding model files missing after extraction."
            )

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self.ensure_model()
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(self.extracted_dir / "tokenizer.json"))
            tok.enable_truncation(max_length=MAX_SEQ_LENGTH)
            tok.enable_padding(pad_id=0, pad_token="[PAD]", length=MAX_SEQ_LENGTH)
            self._tokenizer = tok
        return self._tokenizer

    @property
    def session(self):
        if self._session is None:
            self.ensure_model()
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.extracted_dir / "model.onnx"),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        return self._session

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = [self.tokenizer.encode(t) for t in batch]
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention_mask = np.array(
                [e.attention_mask for e in encoded], dtype=np.int64
            )
            token_type_ids = np.zeros_like(input_ids, dtype=np.int64)
            outputs = self.session.run(
                None,
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                },
            )
            last_hidden_state = outputs[0]
            mask_expanded = np.broadcast_to(
                np.expand_dims(attention_mask, -1), last_hidden_state.shape
            )
            summed = np.sum(last_hidden_state * mask_expanded, axis=1)
            counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            norm[norm == 0] = 1e-12
            normalized = (pooled / norm).astype(np.float32)
            all_embeddings.append(normalized)
        return np.concatenate(all_embeddings, axis=0)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
