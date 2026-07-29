"""
Profile chi phi BUILD (build_bm25_corpus) va LOOKUP (bm25_search, tren moi
cau hoi) cua BM25Okapi (thu vien rank_bm25) theo quy mo corpus that dang co
trong Chroma - dung de root-cause loi #8 trong retrieval-serving-
optimization-report.md ("O corpus lon (2.000 van ban), Hybrid+Cache khong
con nhanh hon ro ret so voi baseline").

GIA THUYET can kiem chung: BM25Okapi.get_scores() la LINEAR SCAN (tinh diem
cho TOAN BO document trong corpus moi lan goi, khong co cau truc ANN nhu
Chroma HNSW) - nen chi phi LOOKUP (khac chi phi BUILD, von da duoc cache o
cap module trong app/chain.py, chi build lai sau moi lan ingest) tang TUYEN
TINH theo so luong chunk trong corpus, trong khi dense retrieval (Chroma)
gan nhu khong doi (O(log n)). Neu dung, day la ly do BM25 "an het" loi ich
cache khi corpus scale len.

Chay: python scripts/profile_bm25.py [--n-queries 50]
Ghi ket qua vao scripts/_bm25_profile_result.json (append them 1 record moi
lan chay, kem timestamp + so chunk - de so sanh giua cac quy mo corpus khac
nhau, vd 2.000 vs 10.000 van ban o Phase 2).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.hybrid_retriever import bm25_search, build_bm25_corpus, tokenize
from app.vectorstore import get_vectorstore

GOLD_SET_PATH = os.path.join(os.path.dirname(__file__), "quality_fixtures", "gold_set_zalo.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "_bm25_profile_result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=50, help="So cau hoi that dung de do lookup")
    args = parser.parse_args()

    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]
    queries = [item["question"] for item in gold[: args.n_queries]]

    store = get_vectorstore()

    print("Dang build BM25 corpus tu Chroma...")
    t0 = time.time()
    corpus = build_bm25_corpus(store)
    build_time = time.time() - t0
    n_chunks = len(corpus.ids)
    print(f"  So chunk trong corpus: {n_chunks}")
    print(f"  Thoi gian BUILD: {build_time:.3f}s")

    print(f"\nDang do LOOKUP tren {len(queries)} cau hoi that...")
    lookup_times = []
    for q in queries:
        t0 = time.time()
        bm25_search(corpus, q, k=20)
        lookup_times.append(time.time() - t0)

    total_lookup = sum(lookup_times)
    avg_lookup = total_lookup / len(lookup_times)
    print(f"  Tong thoi gian lookup ({len(queries)} cau): {total_lookup:.3f}s")
    print(f"  Trung binh/cau: {avg_lookup * 1000:.2f}ms")

    # Do rieng chi phi tokenize (phan RE + strip_diacritics, KHONG phai
    # get_scores) de tach bach 2 nguon chi phi trong lookup.
    t0 = time.time()
    for q in queries:
        tokenize(q)
    tokenize_time = time.time() - t0
    print(f"  Trong do, chi phi tokenize {len(queries)} cau: {tokenize_time:.3f}s "
          f"({tokenize_time / len(queries) * 1000:.2f}ms/cau)")

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_chunks": n_chunks,
        "build_time_s": build_time,
        "n_queries": len(queries),
        "total_lookup_time_s": total_lookup,
        "avg_lookup_time_ms": avg_lookup * 1000,
        "tokenize_time_s": tokenize_time,
    }

    history = []
    if os.path.isfile(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            history = json.load(f)
    history.append(result)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi ket qua vao {OUT_PATH} (tong {len(history)} lan chay tich luy - dung de so sanh quy mo corpus)")


if __name__ == "__main__":
    main()
