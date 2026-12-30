import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.getenv("DATA_ROOT", BASE_DIR / "Hackathon"))
KB_DIR = DATA_ROOT / "Knowledge_Base"

OUTPUT_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"
TABLES_DIR = OUTPUT_DIR / "tables"
VECTOR_DB_DIR = OUTPUT_DIR / "chroma_db"
VECTOR_INDEX_EXPORT = OUTPUT_DIR / "vector_index_export.json"

# No LLM/API-key path exists anywhere in this codebase - the classifier,
# RAG composer, and agents are fully deterministic and offline by design
# (and by explicit preference - see README.md). There is deliberately no
# ENABLE_LLM/OPENAI_API_KEY config here: an earlier draft defined such
# variables without ever wiring them into any code path, which was a real,
# inaccurate claim of optional LLM support. Do not reintroduce config for a
# capability that isn't implemented and verified.

# Embedding model used for Task 2 (local, deterministic, no API key).
# chromadb's bundled ONNXMiniLM_L6_V2 function wraps the pinned
# sentence-transformers/all-MiniLM-L6-v2 ONNX export - a genuine small
# pretrained sentence embedding model, not TF-IDF/BM25.
EMBED_MODEL_NAME = "all-MiniLM-L6-v2-onnx (chromadb DefaultEmbeddingFunction)"

CATEGORIES = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]

RAG_TOP_K_DEFAULT = 4
RAG_TOP_K_MAX = 8

# "chroma" (default, local dev/CI/tests): full ChromaDB + chromadb's bundled
# ONNX embedding function - the "real vector database" path.
# "numpy" (Vercel serverless): src/vector_index_export.NumpyPolicyIndex, a
# frozen exported index + src/local_embedder.py (onnxruntime+tokenizers
# only, no chromadb/kubernetes/opentelemetry transitive deps) - kept at
# bit-identical parity with the chroma backend, see tests/test_rag_parity.py.
RAG_BACKEND = os.getenv("RAG_BACKEND", "chroma").lower()
IS_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
