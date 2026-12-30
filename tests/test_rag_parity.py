import pytest

from src.task2_rag import PolicyRAG
from src.vector_index_export import NumpyPolicyIndex, export_index
from src.config import VECTOR_INDEX_EXPORT

QUERIES = [
    "What is the company's refund policy?",
    "Can a customer replace defective earbuds after five days?",
    "How long is the warranty for audio products?",
    "How long does delivery take to Karachi?",
    "What happens if I was charged twice?",
    "How much does an extended warranty cost?",
    "What is the weather like in Karachi today?",
]


@pytest.fixture(scope="module")
def backends():
    rag = PolicyRAG()
    export_index(rag, path=VECTOR_INDEX_EXPORT)
    idx = NumpyPolicyIndex(VECTOR_INDEX_EXPORT)
    return rag, idx


@pytest.mark.parametrize("query", QUERIES)
def test_retrieval_parity_top_results_match(backends, query):
    rag, idx = backends
    h1 = rag.retrieve(query, top_k=4)
    h2 = idx.retrieve(query, top_k=4)
    assert [h["chunk_id"] for h in h1] == [h["chunk_id"] for h in h2]
    assert h1[0]["score"] == pytest.approx(h2[0]["score"], abs=1e-3)


@pytest.mark.parametrize("query", QUERIES)
def test_answer_parity_sufficiency_and_citations_match(backends, query):
    rag, idx = backends
    a1 = rag.answer(query)
    a2 = idx.answer(query)
    assert a1["sufficient"] == a2["sufficient"]
    assert a1["citations"] == a2["citations"]
