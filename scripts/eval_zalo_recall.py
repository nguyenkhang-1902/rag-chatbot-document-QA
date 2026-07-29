"""
Do Recall@k/MRR THAT tren benchmark THAT (Zalo AI Challenge 2021 Legal Text
Retrieval, 61k+ van ban luat that + 818 cau hoi that, xem
scripts/fetch_zalo_legal_corpus.py) - day la con so DUNG NHAT de dua vao CV
(khac case04: 1 tai lieu/18 cau tu viet tay chi kiem tra chunking, day la
benchmark cong khai da duoc dung trong nghien cuu that ve embedding tieng
Viet).

KHONG CHAY DUOC TRONG SANDBOX VERIFY (can BAAI/bge-m3 that + huggingface.co
bi chan). Chay TREN MAY BAN, THEO THU TU:
    1. python scripts/fetch_zalo_legal_corpus.py --out data/raw/legal_real
    2. python -m app.ingest data/raw          (embed 61k+ van ban that - LAU, co GPU se nhanh hon nhieu)
    3. python scripts/eval_zalo_recall.py

So sanh 3 chien luoc (dense-only / hybrid / hybrid+rerank) tren CUNG 818
cau hoi - moi chien luoc chi retrieve tu CHINH cac chunk co
source bat dau bang "legal_real/" (loai tru cac department khac neu da
ingest chung, tranh nhieu "nhieu" khong lien quan lam sai lech con so).

CHECKPOINT (them 2026-07-23 - chay tren may thuc te co the crash native
giua chung o quy mo lon, xem retrieval-serving-optimization-report.md):
ghi tien do ra CHECKPOINT_PATH sau moi CHECKPOINT_EVERY cau hoi VA sau khi
xong moi chien luoc. Chay lai chinh lenh nay se TU DONG resume tu cho dang
do (bo qua chien luoc da xong, tiep tuc chien luoc dang do tu cau hoi ke
tiep) thay vi lam lai tu dau. Xoa CHECKPOINT_PATH neu muon chay lai hoan
toan tu dau (hoac dung --restart).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import settings
from app.hybrid_retriever import build_bm25_corpus, dense_search_with_scores, hybrid_search
from app.reranker import Reranker
from app.vectorstore import get_vectorstore

GOLD_SET_PATH = os.path.join(os.path.dirname(__file__), "quality_fixtures", "gold_set_zalo.json")
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "quality_fixtures", "_zalo_recall_checkpoint.json")
SOURCE_PREFIX = "legal_real/"
CHECKPOINT_EVERY = 20


def _matches_source(doc, expected_filename: str) -> bool:
    source = doc.metadata.get("source", "")
    return source.endswith(expected_filename)


def _load_checkpoint() -> dict:
    if os.path.isfile(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"completed": {}, "in_progress": None}


def _save_checkpoint(checkpoint: dict) -> None:
    tmp_path = CHECKPOINT_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, CHECKPOINT_PATH)


def _evaluate(name, retrieve_fn, gold_set, k, checkpoint: dict):
    """Danh gia 1 chien luoc, co the RESUME tu checkpoint neu 'in_progress'
    trong checkpoint khop voi 'name' nay (tuc lan chay truoc bi crash giua
    chung o chinh chien luoc nay)."""
    in_progress = checkpoint.get("in_progress")
    if in_progress and in_progress.get("name") == name:
        start_idx = in_progress["next_index"]
        hits = in_progress["hits"]
        reciprocal_ranks = in_progress["reciprocal_ranks"]
        print(f"  [resume] {name}: tiep tuc tu cau {start_idx + 1}/{len(gold_set)} "
              f"(da co {hits} hit, {len(reciprocal_ranks)} ket qua)")
    else:
        start_idx = 0
        hits = 0
        reciprocal_ranks = []

    t0 = time.time()
    for i in range(start_idx, len(gold_set)):
        item = gold_set[i]
        retrieved = retrieve_fn(item["question"])
        rank = None
        for idx, doc in enumerate(retrieved, start=1):
            if _matches_source(doc, item["expected_source_file"]):
                rank = idx
                break
        hits += int(rank is not None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        if (i + 1) % CHECKPOINT_EVERY == 0 or (i + 1) == len(gold_set):
            checkpoint["in_progress"] = {
                "name": name,
                "next_index": i + 1,
                "hits": hits,
                "reciprocal_ranks": reciprocal_ranks,
            }
            _save_checkpoint(checkpoint)
            print(f"  ... {i + 1}/{len(gold_set)} cau hoi (checkpoint da luu)")

    elapsed = time.time() - t0
    total = len(gold_set)
    recall = hits / total
    mrr = sum(reciprocal_ranks) / total
    print(f"\n=== {name} (k={k}) ===")
    print(f"Recall@{k}: {hits}/{total} = {recall:.1%}")
    print(f"MRR: {mrr:.3f}")
    print(f"Thoi gian (lan chay nay, khong tinh phan resume): {elapsed:.1f}s")

    result = {"name": name, "recall_at_k": recall, "hits": hits, "total": total, "mrr": mrr, "elapsed_s": elapsed}
    checkpoint["completed"][name] = result
    checkpoint["in_progress"] = None
    _save_checkpoint(checkpoint)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Chi do tren N cau hoi dau (mac dinh: het 818 cau, co the lau)")
    parser.add_argument("--restart", action="store_true", help="Bo qua checkpoint cu, chay lai tu dau hoan toan")
    parser.add_argument(
        "--gate-thresholds", type=str, default=None,
        help="Danh sach nguong reranker_gate_threshold cach nhau bang dau phay (vd '0.60,0.65,0.70') - "
             "danh gia them 1 chien luoc 'Gated' cho MOI nguong, mo phong dung logic gate that trong "
             "app/chain.py::get_retriever() (confidence dense top-1 >= nguong -> bo qua rerank, dung "
             "thang ket qua hybrid; nguoc lai van rerank). Dung de hieu chinh settings.reranker_gate_"
             "threshold bang du lieu Recall/MRR that thay vi doan (xem docs/engineering/plans/"
             "2026-07-27-hardware-upgrade-benchmark-design.md Phase 1)."
    )
    args = parser.parse_args()

    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]
    if args.limit:
        gold = gold[: args.limit]
    print(f"Dung {len(gold)} cau hoi that tu Zalo Legal Text Retrieval (nguon: {GOLD_SET_PATH})")

    checkpoint = {"completed": {}, "in_progress": None} if args.restart else _load_checkpoint()
    if checkpoint["completed"] or checkpoint["in_progress"]:
        done_names = list(checkpoint["completed"].keys())
        print(f"Tim thay checkpoint: {len(done_names)} chien luoc da xong ({done_names}), "
              f"{'dang do 1 chien luoc' if checkpoint['in_progress'] else 'khong co chien luoc dang do'}")

    store = get_vectorstore()
    k = settings.retriever_top_k
    fetch_k = settings.hybrid_fetch_k
    results = []

    name1 = "1. Dense-only"
    if name1 in checkpoint["completed"]:
        print(f"[skip - da xong] {name1}")
        results.append(checkpoint["completed"][name1])
    else:
        results.append(_evaluate(name1, lambda q: store.similarity_search(q, k=k), gold, k, checkpoint))

    name2 = "2. Hybrid (BM25 + dense, RRF)"
    if name2 in checkpoint["completed"]:
        print(f"[skip - da xong] {name2}")
        results.append(checkpoint["completed"][name2])
    else:
        print("\nDang build BM25 index tren toan bo store (co the mat vai giay/phut o quy mo lon)...")
        bm25_corpus = build_bm25_corpus(store)
        results.append(
            _evaluate(
                name2,
                lambda q: hybrid_search(store, bm25_corpus, q, k=k, fetch_k=fetch_k),
                gold,
                k,
                checkpoint,
            )
        )

    if not args.no_rerank:
        name3 = "3. Hybrid + Reranker"
        if name3 in checkpoint["completed"]:
            print(f"[skip - da xong] {name3}")
            results.append(checkpoint["completed"][name3])
        else:
            if "bm25_corpus" not in dir():
                bm25_corpus = build_bm25_corpus(store)
            reranker = Reranker(settings.reranker_model)

            def _hybrid_rerank(q):
                candidates = hybrid_search(store, bm25_corpus, q, k=fetch_k, fetch_k=fetch_k)
                return reranker.rerank(q, candidates, top_k=k)

            results.append(_evaluate(name3, _hybrid_rerank, gold, k, checkpoint))

    if args.gate_thresholds:
        if "bm25_corpus" not in dir():
            bm25_corpus = build_bm25_corpus(store)
        reranker = Reranker(settings.reranker_model)

        def _make_gated_retriever(threshold):
            def _retrieve(q):
                candidates = hybrid_search(store, bm25_corpus, q, k=fetch_k, fetch_k=fetch_k)
                top_scored = dense_search_with_scores(store, q, k=1)
                if top_scored and top_scored[0][2] >= threshold:
                    return candidates[:k]  # dense du tin, bo qua rerank - giong app/chain.py::get_retriever()
                return reranker.rerank(q, candidates, top_k=k)
            return _retrieve

        for threshold_str in args.gate_thresholds.split(","):
            threshold = float(threshold_str.strip())
            name_gate = f"4. Gated (threshold={threshold:.2f})"
            if name_gate in checkpoint["completed"]:
                print(f"[skip - da xong] {name_gate}")
                results.append(checkpoint["completed"][name_gate])
            else:
                results.append(
                    _evaluate(name_gate, _make_gated_retriever(threshold), gold, k, checkpoint)
                )

    print("\n=== TOM TAT (Recall@k that, benchmark that, ghi thang vao CV duoc) ===")
    for r in results:
        print(f"  {r['name']}: Recall@{k} = {r['recall_at_k']:.1%} ({r['hits']}/{r['total']}), MRR = {r['mrr']:.3f}")

    out_path = os.path.join(os.path.dirname(__file__), "quality_fixtures", "_zalo_recall_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi ket qua vao {out_path}")


if __name__ == "__main__":
    main()
