from src.config import KB_DIR
from src.rag_chunking import chunk_corpus, chunk_document, corpus_fingerprint


def test_corpus_has_expected_chunk_count():
    chunks = chunk_corpus(KB_DIR)
    assert len(chunks) == 15


def test_all_six_documents_represented():
    chunks = chunk_corpus(KB_DIR)
    sources = {c.source for c in chunks}
    assert sources == {
        "Billing_Policy.txt",
        "Delivery_Policy.txt",
        "Order_Fulfillment.txt",
        "Product_Catalog.txt",
        "Return_Policy.txt",
        "Warranty_Policy.txt",
    }


def test_chunk_ids_are_stable_and_unique():
    chunks = chunk_corpus(KB_DIR)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    chunks2 = chunk_corpus(KB_DIR)
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in chunks2]


def test_earbuds_exception_kept_with_its_condition():
    chunks = chunk_corpus(KB_DIR)
    return_chunks = [c for c in chunks if c.source == "Return_Policy.txt"]
    earbuds_chunk = next(c for c in return_chunks if "earbud" in c.text.lower())
    assert (
        "defective" in earbuds_chunk.text.lower()
        or "warranty" in earbuds_chunk.text.lower()
    )


def test_product_catalog_table_kept_intact():
    chunks = chunk_corpus(KB_DIR)
    table_chunks = [
        c for c in chunks if c.source == "Product_Catalog.txt" and c.kind == "table"
    ]
    assert len(table_chunks) == 1
    assert "Earbuds" in table_chunks[0].text
    assert "Cooler" in table_chunks[0].text


def test_sentence_ending_in_digit_range_not_misclassified_as_table():
    chunks = chunk_corpus(KB_DIR)
    delivery_chunks = {
        c.chunk_id: c for c in chunks if c.source == "Delivery_Policy.txt"
    }
    islamabad_chunk = next(c for c in delivery_chunks.values() if "Islamabad" in c.text)
    assert islamabad_chunk.kind == "prose"
    assert "3-6 business days" in islamabad_chunk.text


def test_configurable_chunking_splits_long_paragraphs():
    long_text = "This is a sentence about returns. " * 30  # > 500 chars
    chunks = chunk_document(long_text, "Synthetic_Long.txt", max_chunk_chars=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 150 for c in chunks)  # allows one sentence overflow


def test_empty_document_produces_no_chunks():
    assert chunk_document("", "Empty.txt") == []
    assert chunk_document("   \n\n  ", "Blank.txt") == []


def test_missing_corpus_directory_handled_safely(tmp_path):
    chunks = chunk_corpus(tmp_path / "does_not_exist")
    assert chunks == []


def test_corpus_fingerprint_changes_when_file_changes(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "A.txt").write_text("hello", encoding="utf-8")
    fp1 = corpus_fingerprint(kb)
    (kb / "A.txt").write_text("hello world", encoding="utf-8")
    fp2 = corpus_fingerprint(kb)
    assert fp1 != fp2
