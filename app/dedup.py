"""
Case 8: phat hien du lieu bi trung lap.

3 tang xu ly (2026-07-23, xem docs/engineering/reports/case-studies/
case-08-trung-lap.md):
  1. Exact-hash (DA IMPLEMENT): hash trung/khong trung la nhi phan tuyet
     doi, KHONG co vung xam - xu ly TU DONG (loai chunk, khong chi flag).
  2. Semantic near-dup qua embedding (DA IMPLEMENT, ham find_semantic_
     duplicates): bat truong hop "dien dat lai" (chu khac, y giong het) -
     hash tuyet doi khong bat duoc vi noi dung chu khac nhau. Dung lai
     chinh embedding da tinh khi ingest (giong Case 11), KHONG can LLM.
     Nguong similarity > 0.97 - dung cung ranh gioi voi Case 11
     (similarity > 0.97 o Case 11 chu dong nhuong lai cho Case 8, tranh
     2 co che chong cheo).
  3. Near-dup be mat qua MinHash/LSH (n-gram/shingle, khong dung embedding)
     - bat truong hop trung 1 doan/1 cau nam giua 2 tai lieu khac han nhau
     (Jaccard/overlap coefficient tren shingle cap cau, khong phai cap
     chunk) - CHUA implement, de danh khi corpus lon hon can den. Xem
     case-08-trung-lap.md muc "Con lai".

LLM-as-judge: KHONG can cho ca 3 tang tren - da danh gia (giong Case 6) la
chi phi/do tin cay khong dang so voi loi ich o quy mo nay, va tang 2 da
giai quyet duoc phan "giong ngu nghia, khac ky tu" ma khong can goi LLM.
"""
from __future__ import annotations

import hashlib
import json
import os

import hnswlib

from app.conflict_detection import _cosine_similarity

SEMANTIC_DUP_THRESHOLD = 0.97
SEMANTIC_DUP_K = 3
# So neighbor lay ra khi truy van ANN index TRONG BATCH (khac SEMANTIC_DUP_K
# dung cho query store, giu nguyen) - can lon hon 1 chut vi phai loc bo cac
# candidate CUNG source (xem find_semantic_duplicates), khong phai to hon
# vi ly do chinh xac (threshold 0.97 da rat cao, ban trung thuc su gan nhu
# luon nam trong vai neighbor gan nhat).
BATCH_ANN_QUERY_K = 10


def content_hash(text: str) -> str:
    """SHA-256 tren dung nguyen noi dung chunk - KHONG normalize whitespace,
    vi day la exact-duplicate (khac 1 ky tu la khac hash). Near-duplicate
    (sua nho) thuoc buoc 2, chua implement."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_exact_duplicates(store, chunks: list, k: int = 3) -> tuple[list, list[dict]]:
    """Voi moi chunk sap ingest, tinh content_hash roi kiem tra xem trong
    store da co chunk nao cung hash tu 1 `source` KHAC hay chua (dong thoi
    kiem tra trung ngay trong chinh batch dang ingest - vd 2 file moi thay
    the cung mot doan text).

    Tra ve (chunks_to_keep, duplicate_records):
      - chunks_to_keep: cac chunk KHONG trung, da duoc gan them metadata
        "content_hash" (de lan ingest sau con tra cuu duoc qua store.get),
        se duoc embed nhu binh thuong.
      - duplicate_records: cac chunk bi loai vi trung 100% noi dung voi 1
        source khac - dung de ghi log, KHONG can nguoi review vi day la
        truong hop nhi phan chac chan (khac Case 3/11)."""
    keep = []
    duplicates: list[dict] = []
    seen_in_batch: dict[str, str] = {}

    for chunk in chunks:
        h = content_hash(chunk.page_content)
        source = chunk.metadata.get("source")

        existing = store.get(where={"content_hash": h})
        existing_sources = {
            meta.get("source") for meta in (existing.get("metadatas") or []) if meta
        }
        existing_sources.discard(source)

        batch_dup_source = seen_in_batch.get(h)
        if batch_dup_source and batch_dup_source != source:
            existing_sources.add(batch_dup_source)

        if existing_sources:
            duplicates.append(
                {
                    "content_hash": h,
                    "duplicate_source": source,
                    "original_source": sorted(existing_sources)[0],
                    "content_preview": chunk.page_content[:200],
                    "match_type": "exact_hash",
                    "similarity": 1.0,
                }
            )
            continue

        chunk.metadata["content_hash"] = h
        seen_in_batch[h] = source
        keep.append(chunk)

    return keep, duplicates


def find_semantic_duplicates(
    store,
    chunks: list,
    embeddings,
    threshold: float = SEMANTIC_DUP_THRESHOLD,
    k: int = SEMANTIC_DUP_K,
) -> tuple[list, list[dict]]:
    """Tang 2: bat ban "dien dat lai" (chu khac, nghia gan nhu giong het) ma
    exact-hash (tang 1) khong bat duoc. Chi dung lai embedding da tinh khi
    ingest (giong co che Case 11) - KHONG goi LLM, khong tinh them gi ngoai
    nhung gi von da bat buoc phai co de embed vao Chroma.

    Voi moi chunk (da qua tang 1, tuc khong con trung hash tuyet doi): tinh
    embedding, so voi (a) cac chunk DA DUOC GIU LAI trong CHINH BATCH nay
    (chua kip vao store, vd 2 file moi cung ingest 1 luot dien dat lai
    nhau) va (b) cac chunk source khac DA CO trong store. similarity >
    threshold -> coi la ban dien dat lai, loai khoi luot embed, ghi log.

    Chi phi thuc te: embed lai chunk 1 lan nua o day (ngoai lan Chroma tu
    embed khi add_documents) - khong tranh duoc vi Chroma khong nhan
    embedding tinh san qua API cong khai. Voi quy mo du an hien tai (chay
    model local, khong tra phi theo request) day la chi phi CPU nho, khong
    phai tien that.

    PERF (phat hien 2026-07-24 khi ingest that corpus Zalo Legal Text
    Retrieval quy mo lon - xem case-12): ban dau ham nay goi
    `embeddings.embed_query()` TUNG CHUNK MOT trong vong lap, cong them
    `store.similarity_search(text, ...)` tu embed lai CHINH chunk do LAN
    THU 2 (Chroma tu goi embed_query noi bo), cong them embed_query() tung
    candidate mot - qua nhieu loi goi model rieng le. Do that: BGE-m3 tren
    CPU, 300 van ban mat 27.5 phut - ngoai suy 61k van ban se mat ~90 gio,
    bat kha thi. Sua bang cach: (1) batch toan bo chunk qua 1 lan goi
    `embed_documents()` duy nhat thay vi embed_query() rieng le - giam
    manh overhead goi model lap lai (tokenize + forward pass rieng cho tung
    text); (2) dung `similarity_search_by_vector()` (tai su dung vector da
    tinh) thay vi `similarity_search(text)` (tranh Chroma tu embed lai lan
    2); (3) batch candidate qua embed_documents() thay vi tung candidate
    mot. Van CHUA batch duoc buoc so sanh voi store (van 1 query Chroma/
    chunk), nhung phan cham nhat (goi model embedding rieng le) da giam.

    PERF 2 (2026-09-21, xem checklist tang 1 "Dedup chuyen sang tai dung ANN
    index"): so sanh VOI STORE (duoi day) da dung HNSW san co cua Chroma qua
    similarity_search_by_vector(), KHONG doi. Rieng so sanh TRONG CUNG batch
    (giua cac chunk MOI, chua kip vao store) truoc day la vong lap Python
    O(n^2) - cham khi 1 dot ingest co hang nghin chunk moi (vd bulk-load lan
    dau ca corpus). Thay bang 1 index hnswlib xay dan trong luc duyet qua
    batch (hnswlib la dependency co san cua chromadb, khong can cai them) -
    O(n log n). ANN la XAP XI (khong dam bao tim dung 100% neighbor gan
    nhat), chap nhan duoc o day vi threshold rat cao (0.97): cap trung thuc
    su gan nhau gan nhu luon nam trong vai neighbor gan nhat cua nhau.

    Tra ve (chunks_to_keep, duplicate_records) - cung format voi
    find_exact_duplicates (them field "similarity", "match_type")."""
    keep = []
    duplicates: list[dict] = []

    if not chunks:
        return keep, duplicates

    all_vecs = embeddings.embed_documents([c.page_content for c in chunks])

    batch_index = hnswlib.Index(space="cosine", dim=len(all_vecs[0]))
    batch_index.init_index(max_elements=len(chunks), ef_construction=200, M=16)
    batch_index.set_ef(max(50, BATCH_ANN_QUERY_K * 4))
    batch_labels: dict[int, tuple[str, str]] = {}  # label -> (source, content)

    for chunk, vec in zip(chunks, all_vecs):
        source = chunk.metadata.get("source")

        matched = None
        if batch_labels:
            query_k = min(len(batch_labels), BATCH_ANN_QUERY_K)
            labels, distances = batch_index.knn_query([vec], k=query_k)
            for label, distance in zip(labels[0], distances[0]):
                cand_source, cand_content = batch_labels[int(label)]
                if cand_source == source:
                    continue
                score = 1 - float(distance)  # cosine space: distance = 1 - cosine_similarity
                if score > threshold:
                    matched = (cand_source, cand_content, score)
                    break

        if matched is None:
            filter_ = {"source": {"$ne": source}} if source else None
            candidates = store.similarity_search_by_vector(vec, k=k, filter=filter_)
            candidates = [c for c in candidates if c.metadata.get("source") != source]
            if candidates:
                cand_vecs = embeddings.embed_documents([c.page_content for c in candidates])
                for cand, cand_vec in zip(candidates, cand_vecs):
                    score = _cosine_similarity(vec, cand_vec)
                    if score > threshold:
                        matched = (cand.metadata.get("source"), cand.page_content, score)
                        break

        if matched:
            original_source, _original_content, score = matched
            duplicates.append(
                {
                    "content_hash": chunk.metadata.get("content_hash") or content_hash(chunk.page_content),
                    "duplicate_source": source,
                    "original_source": original_source,
                    "content_preview": chunk.page_content[:200],
                    "match_type": "semantic_embedding",
                    "similarity": round(score, 4),
                }
            )
            continue

        label = len(batch_labels)
        batch_index.add_items([vec], [label])
        batch_labels[label] = (source, chunk.page_content)
        keep.append(chunk)

    return keep, duplicates


def append_dedup_log(records: list[dict], log_path: str) -> int:
    """Ghi lai cac chunk da bi loai vi trung lap (day la NHAT KY - da xoa
    xong roi, khac voi flagged_files.json/conflict_flags.json cua Case 3/11
    la "cho nguoi review quyet dinh"). Dedup theo (content_hash,
    duplicate_source) de khong ghi lap khi chay lai ingest nhieu lan."""
    existing: list[dict] = []
    seen_keys = set()
    if os.path.isfile(log_path):
        with open(log_path, encoding="utf-8") as f:
            existing = json.load(f)
        seen_keys = {(r["content_hash"], r["duplicate_source"]) for r in existing}

    added = 0
    for record in records:
        key = (record["content_hash"], record["duplicate_source"])
        if key not in seen_keys:
            existing.append(record)
            seen_keys.add(key)
            added += 1

    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return added
