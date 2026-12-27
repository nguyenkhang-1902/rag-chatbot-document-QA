from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.dedup import (
    append_dedup_log,
    content_hash,
    find_exact_duplicates,
    find_semantic_duplicates,
)


class _FakeEmbeddings:
    """Embedding gia dua tren hash noi dung - du dung cho dedup vi logic chi
    quan tam content_hash (metadata), khong quan tam gia tri vector."""

    def embed_documents(self, texts):
        return [[float(len(t) % 5), 0.1, 0.2] for t in texts]

    def embed_query(self, text):
        return [float(len(text) % 5), 0.1, 0.2]


def _build_store(tmp_path):
    return Chroma(
        collection_name="test",
        embedding_function=_FakeEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )


# Vector 3 chieu dung sao (giong quy uoc test_conflict_detection.py) de biet
# truoc chinh xac cosine similarity: PARAPHRASE=0.98 (qua nguong 0.97 - semantic
# dup), CONFLICT=0.9 (duoi nguong - thuoc pham vi Case 11, khong phai Case 8),
# UNRELATED=0.0 (khac chu de).
_SEM_VECTORS = {
    "BASE - nghi phep 12 ngay moi nam": [1.0, 0.0, 0.0],
    "PARAPHRASE - moi nam duoc nghi phep 12 ngay": [0.98, 0.19899, 0.0],
    "CONFLICT - nghi phep 20 ngay moi nam": [0.9, 0.43589, 0.0],
    "UNRELATED - quy trinh mua sam thiet bi": [0.0, 0.0, 1.0],
    "BATCH A - chinh sach lam viec tu xa": [1.0, 0.0, 0.0],
    "BATCH B - dien dat lai chinh sach lam viec tu xa": [0.99, 0.14107, 0.0],
    "BATCH C - danh gia nhan su quy": [0.0, 1.0, 0.0],
}


class _FixedVectorEmbeddings:
    """Embedding gia tra ve vector CO SAN theo tung text - kiem soat chinh
    xac cosine similarity tung cap, dung de test find_semantic_duplicates."""

    def embed_documents(self, texts):
        return [_SEM_VECTORS[t] for t in texts]

    def embed_query(self, text):
        return _SEM_VECTORS[text]


def _build_semantic_store(tmp_path, texts_and_sources):
    store = Chroma(
        collection_name="test",
        embedding_function=_FixedVectorEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    if texts_and_sources:
        texts, sources = zip(*texts_and_sources)
        store.add_texts(list(texts), metadatas=[{"source": s} for s in sources])
    return store


def test_content_hash_is_deterministic_and_exact():
    assert content_hash("Nghỉ phép 12 ngày") == content_hash("Nghỉ phép 12 ngày")
    assert content_hash("Nghỉ phép 12 ngày") != content_hash("Nghỉ phép 12 ngày ")


def test_new_unique_chunk_is_kept_and_tagged_with_hash(tmp_path):
    store = _build_store(tmp_path)
    chunk = Document(page_content="Chính sách A", metadata={"source": "a.md"})

    kept, duplicates = find_exact_duplicates(store, [chunk])

    assert duplicates == []
    assert len(kept) == 1
    assert kept[0].metadata["content_hash"] == content_hash("Chính sách A")


def test_exact_duplicate_from_different_source_is_dropped(tmp_path):
    store = _build_store(tmp_path)
    original = Document(page_content="Chính sách A: nghỉ 12 ngày.", metadata={"source": "a.md"})
    kept, _ = find_exact_duplicates(store, [original])
    store.add_documents(kept)

    duplicate = Document(
        page_content="Chính sách A: nghỉ 12 ngày.", metadata={"source": "a_copy.md"}
    )
    kept2, duplicates2 = find_exact_duplicates(store, [duplicate])

    assert kept2 == []
    assert len(duplicates2) == 1
    assert duplicates2[0]["duplicate_source"] == "a_copy.md"
    assert duplicates2[0]["original_source"] == "a.md"


def test_same_content_reingested_for_same_source_is_not_flagged(tmp_path):
    """File tu doi voi chinh no (vd incremental ingest re-hash lai) khong
    duoc tinh la 'trung lap' - chi trung lap khi source KHAC nhau."""
    store = _build_store(tmp_path)
    doc = Document(page_content="Chính sách A.", metadata={"source": "a.md"})
    kept, _ = find_exact_duplicates(store, [doc])
    store.add_documents(kept)

    same_source_again = Document(page_content="Chính sách A.", metadata={"source": "a.md"})
    kept2, duplicates2 = find_exact_duplicates(store, [same_source_again])

    assert duplicates2 == []
    assert len(kept2) == 1


def test_duplicate_within_same_batch_is_caught_before_embedding(tmp_path):
    """2 file MOI cung luc chua tung o trong store, nhung trung nhau ngay
    trong chinh batch dang ingest - phai bat duoc ma khong can 2 luot ingest
    rieng biet."""
    store = _build_store(tmp_path)
    chunk_a = Document(page_content="Nội dung y hệt nhau.", metadata={"source": "x.md"})
    chunk_b = Document(page_content="Nội dung y hệt nhau.", metadata={"source": "y.md"})

    kept, duplicates = find_exact_duplicates(store, [chunk_a, chunk_b])

    assert len(kept) == 1 and kept[0].metadata["source"] == "x.md"
    assert len(duplicates) == 1 and duplicates[0]["duplicate_source"] == "y.md"


def test_semantic_duplicate_paraphrase_is_detected_via_embedding(tmp_path):
    """Chu khac, y giong het (cosine > 0.97) - exact-hash khong bat duoc vi
    noi dung ky tu khac nhau, phai qua tang 2 (embedding) moi bat duoc."""
    store = _build_semantic_store(tmp_path, [("BASE - nghi phep 12 ngay moi nam", "a.md")])
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="PARAPHRASE - moi nam duoc nghi phep 12 ngay",
        metadata={"source": "b.md"},
    )

    kept, duplicates = find_semantic_duplicates(store, [new_chunk], embeddings)

    assert kept == []
    assert len(duplicates) == 1
    assert duplicates[0]["match_type"] == "semantic_embedding"
    assert duplicates[0]["duplicate_source"] == "b.md"
    assert duplicates[0]["original_source"] == "a.md"
    assert duplicates[0]["similarity"] > 0.97


def test_similarity_below_threshold_is_kept_not_treated_as_dup(tmp_path):
    """similarity 0.9 (vung Case 11 - nghi xung dot) khong duoc coi la
    trung lap o Case 8 - tranh 2 co che chong cheo."""
    store = _build_semantic_store(tmp_path, [("BASE - nghi phep 12 ngay moi nam", "a.md")])
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="CONFLICT - nghi phep 20 ngay moi nam", metadata={"source": "b.md"}
    )

    kept, duplicates = find_semantic_duplicates(store, [new_chunk], embeddings)

    assert duplicates == []
    assert len(kept) == 1


def test_unrelated_chunk_is_kept_by_semantic_layer(tmp_path):
    store = _build_semantic_store(tmp_path, [("BASE - nghi phep 12 ngay moi nam", "a.md")])
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="UNRELATED - quy trinh mua sam thiet bi", metadata={"source": "b.md"}
    )

    kept, duplicates = find_semantic_duplicates(store, [new_chunk], embeddings)

    assert duplicates == []
    assert len(kept) == 1


def test_semantic_duplicate_within_same_batch_is_caught(tmp_path):
    """2 file MOI cung ingest 1 luot, chua tung co trong store, nhung dien
    dat lai nhau (cosine > 0.97) - phai bat duoc ngay trong batch."""
    store = _build_semantic_store(tmp_path, [])
    embeddings = _FixedVectorEmbeddings()
    chunk_a = Document(
        page_content="BATCH A - chinh sach lam viec tu xa", metadata={"source": "x.md"}
    )
    chunk_b = Document(
        page_content="BATCH B - dien dat lai chinh sach lam viec tu xa",
        metadata={"source": "y.md"},
    )

    kept, duplicates = find_semantic_duplicates(store, [chunk_a, chunk_b], embeddings)

    assert len(kept) == 1 and kept[0].metadata["source"] == "x.md"
    assert len(duplicates) == 1
    assert duplicates[0]["duplicate_source"] == "y.md"
    assert duplicates[0]["original_source"] == "x.md"


def test_semantic_duplicate_found_within_larger_batch_with_unrelated_noise(tmp_path):
    """Batch > 2 phan tu, xen ke unrelated truoc/sau cap trung lap - dam
    bao ANN index (hnswlib, xem PERF 2 trong find_semantic_duplicates) van
    tim dung cap that su gan nhau, khong chi hoat dong dung voi batch chi
    co 2 phan tu nhu cac test truoc."""
    store = _build_semantic_store(tmp_path, [])
    embeddings = _FixedVectorEmbeddings()
    docs = [
        Document(page_content="UNRELATED - quy trinh mua sam thiet bi", metadata={"source": "u1.md"}),
        Document(page_content="BATCH A - chinh sach lam viec tu xa", metadata={"source": "x.md"}),
        Document(page_content="BATCH C - danh gia nhan su quy", metadata={"source": "u2.md"}),
        Document(
            page_content="BATCH B - dien dat lai chinh sach lam viec tu xa",
            metadata={"source": "y.md"},
        ),
    ]

    kept, duplicates = find_semantic_duplicates(store, docs, embeddings)

    kept_sources = {d.metadata["source"] for d in kept}
    assert kept_sources == {"u1.md", "x.md", "u2.md"}
    assert len(duplicates) == 1
    assert duplicates[0]["duplicate_source"] == "y.md"
    assert duplicates[0]["original_source"] == "x.md"


def test_append_dedup_log_deduplicates_across_runs(tmp_path):
    log_path = str(tmp_path / "dedup_log.json")
    record = {
        "content_hash": content_hash("Chính sách A."),
        "duplicate_source": "a_copy.md",
        "original_source": "a.md",
        "content_preview": "Chính sách A.",
    }

    added_first = append_dedup_log([record], log_path)
    added_second = append_dedup_log([record], log_path)

    assert added_first == 1
    assert added_second == 0
