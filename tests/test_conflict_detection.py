"""
Test app/conflict_detection.py bang embedding gia CO KIEM SOAT (vector cu
the, khong phai hash-based nhu cac test khac trong project) - de kiem chung
dung 3 vung nguong (gan trung lap / nghi xung dot / khong lien quan) hoat
dong dung, khong phu thuoc model that (BAAI/bge-m3 qua nang de chay trong
CI/sandbox).
"""
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.conflict_detection import append_conflict_flags, find_potential_conflicts

# Vector 3 chieu dung sao cho cosine similarity biet truoc chinh xac so voi
# BASE=[1,0,0]: CONFLICT=0.9 (trong vung [0.80,0.97]), NEARDUP=0.995 (qua
# cao, thuoc pham vi dedup - Case 8), UNRELATED=0.0 (khac chu de hoan toan).
_VECTORS = {
    "BASE - chinh sach nghi phep 12 ngay": [1.0, 0.0, 0.0],
    "CONFLICT - chinh sach nghi phep 20 ngay": [0.9, 0.43589, 0.0],
    "NEARDUP - chinh sach nghi phep 12 ngay/nam": [0.995, 0.09987, 0.0],
    "UNRELATED - quy trinh mua sam thiet bi": [0.0, 0.0, 1.0],
}


class _FixedVectorEmbeddings:
    """Embedding gia tra ve vector CO SAN theo tung text - cho phep kiem soat
    chinh xac cosine similarity giua cac cap, khong phu thuoc hash ngau nhien."""

    def embed_documents(self, texts):
        return [_VECTORS[t] for t in texts]

    def embed_query(self, text):
        return _VECTORS[text]


def _build_store(tmp_path):
    store = Chroma(
        collection_name="test",
        embedding_function=_FixedVectorEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(
        ["BASE - chinh sach nghi phep 12 ngay"],
        metadatas=[{"source": "hr/policy_v1.md"}],
    )
    return store


def test_same_topic_different_facts_is_flagged_as_conflict(tmp_path):
    store = _build_store(tmp_path)
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="CONFLICT - chinh sach nghi phep 20 ngay",
        metadata={"source": "hr/policy_v2_khac_phong_ban.md"},
    )

    flags = find_potential_conflicts(store, [new_chunk], embeddings)

    assert len(flags) == 1
    assert flags[0]["existing_source"] == "hr/policy_v1.md"
    assert 0.80 <= flags[0]["similarity"] <= 0.97


def test_near_duplicate_is_not_flagged_as_conflict(tmp_path):
    """Similarity qua cao (>0.97) la pham vi Case 8 (dedup), khong phai
    Case content-conflict - tranh chong cheo 2 co che."""
    store = _build_store(tmp_path)
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="NEARDUP - chinh sach nghi phep 12 ngay/nam",
        metadata={"source": "hr/policy_copy.md"},
    )

    flags = find_potential_conflicts(store, [new_chunk], embeddings)
    assert flags == []


def test_unrelated_topic_is_not_flagged(tmp_path):
    store = _build_store(tmp_path)
    embeddings = _FixedVectorEmbeddings()
    new_chunk = Document(
        page_content="UNRELATED - quy trinh mua sam thiet bi",
        metadata={"source": "engineering/procurement.md"},
    )

    flags = find_potential_conflicts(store, [new_chunk], embeddings)
    assert flags == []


def test_append_conflict_flags_deduplicates_across_runs(tmp_path):
    flag_path = str(tmp_path / "conflict_flags.json")
    flag = {
        "new_source": "hr/policy_v2.md",
        "new_content": "CONFLICT text",
        "existing_source": "hr/policy_v1.md",
        "existing_content": "BASE text",
        "similarity": 0.9,
    }

    added_first = append_conflict_flags([flag], flag_path)
    added_second = append_conflict_flags([flag], flag_path)  # chay lai, khong doi

    assert added_first == 1
    assert added_second == 0  # da co roi, khong ghi trung
