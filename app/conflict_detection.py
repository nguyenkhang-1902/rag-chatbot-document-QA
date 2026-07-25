"""
Phat hien "content conflict": chunk moi ingest co cung chu de voi 1 chunk da
co trong vector store nhung noi dung/facts khac nhau (khong phai duplicate,
khong phai khong lien quan).

Quyet dinh thiet ke (2026-07-23, xem docs/engineering/reports/case-studies/
case-11-content-conflict-detection.md): CHI dung phep toan vector
(cosine similarity tu chinh embedding model da dung de index - BAAI/bge-m3),
KHONG goi LLM. Ly do: LLM-as-judge cho tung cap chunk nghi ngo se rat nhieu
cap can cham (O(so_chunk_moi x so_lang_gieng)), chi phi/thoi gian khong dang
so voi loi ich - dung dung ket qua da co san tu buoc embedding (von da bat
buoc phai chay de ingest), khong tinh them gi ca.

Nguyen tac phan vung theo cosine similarity (0..1, giong het = 1.0):
  > 0.97           gan nhu trung lap    -> thuoc pham vi Case 8 (dedup, xem
                    app/dedup.py::find_semantic_duplicates - da implement),
                    KHONG flag o day
  [0.80, 0.97]      cung chu de, khac chi tiet -> NGHI XUNG DOT, flag de nguoi that xem lai
  < 0.80            khac chu de          -> khong lien quan, bo qua

Nguong 0.80/0.97 la diem khoi dau uoc luong, CHUA tune tren du lieu that (embedding
model that BAAI/bge-m3 chua chay duoc trong sandbox nay - xem test bang fake
embeddings co kiem soat). Can hieu chinh lai khi co corpus that lon hon.

Khong tu dong xoa/sua gi ca - chi tra ve danh sach flag de nguoi review,
dung chung "flag + note" convention da chot o Case 3 (flagged_files.json).

Nguong 0.80/0.97 chua tune tren embedding that (BGE-m3) - xem gioi han
trong docs/engineering/reports/case-studies/case-11-content-conflict-detection.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

from langchain_core.documents import Document

CONFLICT_LOW = 0.80
CONFLICT_HIGH = 0.97
DEFAULT_K = 5


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def find_potential_conflicts(
    store,
    new_chunks: list[Document],
    embeddings,
    low: float = CONFLICT_LOW,
    high: float = CONFLICT_HIGH,
    k: int = DEFAULT_K,
) -> list[dict]:
    """Voi moi chunk vua duoc them (new_chunks), tim trong store cac chunk co
    source KHAC (loai tru chinh no/cac phien ban cu cua cung file - da xu ly
    rieng boi incremental ingest) roi tinh cosine similarity truc tiep tu
    embedding - KHONG dung 'relevance score' cua Chroma vi cach quy doi phu
    thuoc distance metric cau hinh cho collection, de gay hieu nham.

    Tra ve list[dict]: new_source, new_content, existing_source,
    existing_content, similarity - danh cho nguoi review, KHONG tu dong xoa/sua."""
    flagged: list[dict] = []
    for chunk in new_chunks:
        source = chunk.metadata.get("source")
        query_vec = embeddings.embed_query(chunk.page_content)

        filter_ = {"source": {"$ne": source}} if source else None
        candidates = store.similarity_search(chunk.page_content, k=k, filter=filter_)

        for cand in candidates:
            if cand.metadata.get("source") == source:
                continue
            cand_vec = embeddings.embed_query(cand.page_content)
            score = _cosine_similarity(query_vec, cand_vec)
            if low <= score <= high:
                flagged.append(
                    {
                        "new_source": source,
                        "new_content": chunk.page_content,
                        "existing_source": cand.metadata.get("source"),
                        "existing_content": cand.page_content,
                        "similarity": round(score, 4),
                    }
                )
    return flagged


def _flag_key(flag: dict) -> str:
    """Khoa duy nhat cho 1 cap flag - dung de tranh ghi trung lap khi chay
    lai nhieu lan (giong co che hash trong flagged_files.json o Case 3)."""
    raw = f"{flag['new_source']}|{flag['existing_source']}|{flag['new_content']}|{flag['existing_content']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def append_conflict_flags(flags: list[dict], flag_path: str) -> int:
    """Ghi them cac flag moi vao file JSON (khong ghi trung), tra ve so flag
    moi thuc su duoc them (da tru trung)."""
    existing: dict[str, dict] = {}
    if os.path.isfile(flag_path):
        with open(flag_path, encoding="utf-8") as f:
            existing = {item["key"]: item for item in json.load(f)}

    added = 0
    for flag in flags:
        key = _flag_key(flag)
        if key not in existing:
            existing[key] = {"key": key, "status": "pending_review", **flag}
            added += 1

    parent = os.path.dirname(flag_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(flag_path, "w", encoding="utf-8") as f:
        json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
    return added
