"""
Case 4 + Hybrid Search/Reranker: do Recall@k/MRR THAT tren tai lieu dai,
dung embedding that (BAAI/bge-m3) qua Chroma - KHONG chay duoc trong
sandbox verify (model qua nang de tai + huggingface.co bi chan qua
allowlist proxy trong sandbox, da xac minh truc tiep bang curl). Chay
script nay TREN MAY NGUOI DUNG (venv that co du dependency + mang that).

So sanh 3 chien luoc retrieval TREN CUNG 1 gold set (18 fact, xem
gold_set.json), de co con so THAT cho CV (khong bia):
  1. dense-only  : store.similarity_search() (ban goc, chi embedding)
  2. hybrid       : BM25 (that, khong can model) + dense qua RRF
                    (app/hybrid_retriever.py)
  3. hybrid+rerank: hybrid o tren, roi rerank lai bang cross-encoder
                    (BAAI/bge-reranker-v2-m3, app/reranker.py) - CAN torch,
                    lan dau tai model ~1.1GB.

LUU Y VE QUY MO: gold set nay chi co 18 cau hoi tren 1 tai lieu dai (~31
chunk) - DU de kiem tra dung/sai cua tung chien luoc retrieval va so sanh
tuong doi giua chung, nhung KHONG phai benchmark quy mo 50k+ tai lieu.
Muon co con so Recall@k o quy mo lon hon, chay
scripts/fetch_real_corpus.py truoc (lay corpus that 10k+), roi sua GOLD_SET
tro sang bo cau hoi phu hop voi corpus do (gold_set.json hien tai gan chat
voi noi dung so-tay-nhan-vien-tong-hop.md, khong dung duoc cho corpus
khac).

Cach chay:
    python scripts/quality_fixtures/eval_large_doc_recall.py           # ca 3 chien luoc
    python scripts/quality_fixtures/eval_large_doc_recall.py --no-rerank  # bo qua reranker (nhanh hon, khong can torch)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.hybrid_retriever import build_bm25_corpus, hybrid_search
from app.ingest import split_documents
from app.reranker import Reranker
from app.vectorstore import get_embeddings

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "fixtures", "case04_large_doc"
)
DOC_PATH = os.path.join(FIXTURE_DIR, "so-tay-nhan-vien-tong-hop.md")
GOLD_SET_PATH = os.path.join(FIXTURE_DIR, "gold_set.json")


def _evaluate(name, retrieve_fn, gold_set, k):
    hits = 0
    reciprocal_ranks = []
    by_position: dict[str, list[bool]] = {}

    for item in gold_set:
        keywords = item["expected_answer_contains"]
        retrieved = retrieve_fn(item["question"])

        rank = None
        for idx, chunk in enumerate(retrieved, start=1):
            if all(kw in chunk.page_content for kw in keywords):
                rank = idx
                break

        hit = rank is not None
        hits += int(hit)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        by_position.setdefault(item["position_in_doc"], []).append(hit)

    total = len(gold_set)
    recall = hits / total
    mrr = sum(reciprocal_ranks) / total

    print(f"\n=== {name} (k={k}) ===")
    print(f"Recall@{k}: {hits}/{total} = {recall:.1%}")
    print(f"MRR: {mrr:.3f}")
    for position, hit_list in by_position.items():
        h = sum(hit_list)
        print(f"  {position}: {h}/{len(hit_list)} = {h / len(hit_list):.1%}")

    return {"name": name, "recall_at_k": recall, "hits": hits, "total": total, "mrr": mrr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-rerank", action="store_true", help="Bo qua chien luoc hybrid+rerank (khong can torch)")
    args = parser.parse_args()

    with open(DOC_PATH, encoding="utf-8") as f:
        text = f.read()
    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]

    print("Dang tai embedding model (BAAI/bge-m3, lan dau co the mat vai phut)...")
    t0 = time.time()
    embeddings = get_embeddings()
    print(f"  xong trong {time.time() - t0:.1f}s")

    doc = Document(page_content=text, metadata={"source": "so-tay-nhan-vien-tong-hop.md"})
    chunks = split_documents([doc], chunk_size=800, chunk_overlap=100)
    # content_hash bat buoc de hybrid_search() gop hang BM25/dense (xem
    # app/hybrid_retriever.py) - o pipeline that day duoc gan boi
    # app/dedup.py::find_exact_duplicates khi ingest, o day gan tay vi
    # script nay bo qua buoc dedup (khong can cho muc dich do recall).
    import hashlib

    for c in chunks:
        c.metadata["content_hash"] = hashlib.sha256(c.page_content.encode("utf-8")).hexdigest()
    print(f"Da chia thanh {len(chunks)} chunk, dang embed + index vao Chroma tam thoi...")

    store = Chroma(
        collection_name="case04_eval_tmp",
        embedding_function=embeddings,
        persist_directory=os.path.join(FIXTURE_DIR, "_eval_chroma_db"),
    )
    store.add_documents(chunks)

    k = settings.retriever_top_k
    fetch_k = settings.hybrid_fetch_k
    results_summary = []

    # 1. Dense-only (ban goc, truoc khi co hybrid/rerank)
    results_summary.append(
        _evaluate("1. Dense-only (ban goc)", lambda q: store.similarity_search(q, k=k), gold, k)
    )

    # 2. Hybrid (BM25 + dense qua RRF)
    bm25_corpus = build_bm25_corpus(store)
    results_summary.append(
        _evaluate(
            "2. Hybrid (BM25 + dense, RRF)",
            lambda q: hybrid_search(store, bm25_corpus, q, k=k, fetch_k=fetch_k),
            gold,
            k,
        )
    )

    # 3. Hybrid + reranker (can torch + tai model rieng)
    if not args.no_rerank:
        print(f"\nDang tai reranker model ({settings.reranker_model}, lan dau co the mat vai phut)...")
        reranker = Reranker(settings.reranker_model)

        def _hybrid_rerank(q):
            candidates = hybrid_search(store, bm25_corpus, q, k=fetch_k, fetch_k=fetch_k)
            return reranker.rerank(q, candidates, top_k=k)

        results_summary.append(_evaluate("3. Hybrid + Reranker (BGE-Reranker)", _hybrid_rerank, gold, k))

    print("\n=== TOM TAT SO SANH (con so THAT, do tren gold set 18 cau/1 tai lieu) ===")
    for r in results_summary:
        print(f"  {r['name']}: Recall@{k} = {r['recall_at_k']:.1%} ({r['hits']}/{r['total']}), MRR = {r['mrr']:.3f}")

    out_path = os.path.join(FIXTURE_DIR, "_recall_comparison_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi ket qua chi tiet vao {out_path}")

    store.delete_collection()


if __name__ == "__main__":
    main()
