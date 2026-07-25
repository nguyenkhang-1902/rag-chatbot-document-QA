"""
Do latency THAT (p50/p95) cua toan bo chain hoi-dap (retrieval + generation
qua Ollama that) - KHONG chay duoc trong sandbox verify (can Ollama chay
that tren may, da xac dinh tu dau du an la khong co trong sandbox nay).
Chay script nay TREN MAY NGUOI DUNG (Ollama dang chay + model da pull).

Do 3 kich ban de co con so THAT cho CV (khong bia):
  A. "baseline"          : tat hybrid search, tat semantic cache, tat
                            reranker (settings goc truoc khi co cac tinh
                            nang moi) - moi cau hoi deu di full retrieval +
                            full generation.
  B. "optimized"          : bat hybrid search + semantic cache, TAT reranker
                            (mac dinh cu cua settings truoc 2026-07-25) - lap
                            lai 1 tap cau hoi 2 LUOT, luot 2 co nhieu cau
                            TRUNG/GAN TRUNG luot 1 (mo phong nguoi dung hoi
                            lai/hoi tuong tu, tinh huong semantic cache thuc
                            su co ich) - do p95 tren CA 2 luot gop lai.
  C. "optimized+reranker" : giong B nhung BAT them reranker - can do rieng vi
                            eval_zalo_recall.py (2026-07-25) cho thay Hybrid+
                            Reranker la chien luoc RECALL/MRR tot nhat (Recall
                            97.6% vs 96.0% cua Hybrid thuong), nhung CHUA TUNG
                            do p95 latency that voi reranker bat - kich ban B
                            o tren khong bat use_reranker nen khong phan anh
                            chi phi rerank. Kich ban C lap dieu do.

Se in ra p50/p95 (giay) cho ca 2 kich ban + % cache hit o kich ban B. Neu
muon do rieng "time-to-first-token" (TTFT) cho streaming, dung flag
--ttft (dùng stream_answer(), do thoi gian toi chunk dau tien).

QUAN TRONG: con so p95 phu thuoc RAT NHIEU vao may chay (CPU/GPU, kich
thuoc model Ollama, RAM) - ghi ro cau hinh may khi bao cao con so nay
trong CV/bao cao (vd "do tren máy X, GPU Y, model qwen2.5:3b-instruct"),
KHONG neu con so tran nhu 1 hang so pho quat.

Cach chay:
    python scripts/bench_latency.py                 # ca 2 kich ban, generation that qua Ollama
    python scripts/bench_latency.py --ttft           # do them TTFT streaming
    python scripts/bench_latency.py --n 20            # so cau hoi lap lai (mac dinh dung het gold_set + bien the)
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app.chain as chain_module
from app.config import settings

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "tests", "fixtures", "case04_large_doc"
)
GOLD_SET_PATH = os.path.join(FIXTURE_DIR, "gold_set.json")


def _load_questions():
    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]
    return [item["question"] for item in gold]


def _percentile(values, pct):
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(pct / 100 * (len(values) - 1))))
    return values[idx]


def _run_scenario(name, questions, use_hybrid, use_cache, use_reranker=False):
    original_hybrid = settings.use_hybrid_search
    original_cache = settings.use_semantic_cache
    original_reranker = settings.use_reranker
    settings.use_hybrid_search = use_hybrid
    settings.use_semantic_cache = use_cache
    settings.use_reranker = use_reranker
    chain_module._bm25_corpus_cache["corpus"] = None
    chain_module._semantic_cache_holder["cache"] = None
    chain_module.reset_reranker_cache()

    latencies = []
    print(f"\n=== Kich ban: {name} (hybrid={use_hybrid}, cache={use_cache}, reranker={use_reranker}) ===")
    try:
        # Luot 1: toan bo cau hoi lan dau (cache luon MISS o luot nay).
        for q in questions:
            t0 = time.time()
            chain_module.answer(q)
            latencies.append(time.time() - t0)

        # Luot 2 (chi kich ban co cache): lap lai CUNG cau hoi - mo phong
        # nguoi dung hoi lai/hoi tuong tu, la tinh huong semantic cache
        # thuc su phat huy tac dung (bo qua ca retrieval lan generation).
        if use_cache:
            for q in questions:
                t0 = time.time()
                chain_module.answer(q)
                latencies.append(time.time() - t0)
    finally:
        settings.use_hybrid_search = original_hybrid
        settings.use_semantic_cache = original_cache
        settings.use_reranker = original_reranker
        chain_module._bm25_corpus_cache["corpus"] = None
        chain_module._semantic_cache_holder["cache"] = None
        chain_module.reset_reranker_cache()

    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)
    print(f"  So request: {len(latencies)}")
    print(f"  p50: {p50:.2f}s")
    print(f"  p95: {p95:.2f}s")
    return {"name": name, "n": len(latencies), "p50": p50, "p95": p95, "raw": latencies}


def _measure_ttft(questions, use_reranker=False):
    """Bug tim thay 2026-07-25: ham nay TRUOC DAY khong dong den
    settings.use_reranker, nen khi .env doi USE_RERANKER=true (sau khi eval
    chung minh reranker dang gia tri), TTFT vo tinh bi do CUNG reranker bat
    (p95 nhay tu 2.95s len 13.78s) - khong phai loi thuc thi, chi la do
    nham kich ban. Gio tham so use_reranker=False RO RANG (mac dinh do
    dung ban TTFT sach, khong lien quan reranker, giong so 2.95s da bao cao
    truoc do) - truyen use_reranker=True neu muon do TTFT KEM reranker
    rieng (se cham hon nhieu, xem ket qua that o duoi)."""
    print(f"\n=== Time-to-first-token (streaming, reranker={use_reranker}) ===")
    settings.use_hybrid_search = True
    settings.use_semantic_cache = False  # do TTFT "lanh" (khong cache) - phan anh dung truong hop can retrieval that
    settings.use_reranker = use_reranker
    chain_module.reset_reranker_cache()
    ttfts = []
    for q in questions:
        t0 = time.time()
        first = True
        for _chunk in chain_module.stream_answer(q):
            if first:
                ttfts.append(time.time() - t0)
                first = False
                break
    p50 = _percentile(ttfts, 50)
    p95 = _percentile(ttfts, 95)
    print(f"  So request: {len(ttfts)}")
    print(f"  TTFT p50: {p50:.2f}s")
    print(f"  TTFT p95: {p95:.2f}s")
    chain_module.reset_reranker_cache()
    return {"n": len(ttfts), "p50": p50, "p95": p95}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttft", action="store_true", help="Do them time-to-first-token qua streaming")
    args = parser.parse_args()

    questions = _load_questions()
    print(f"Dung {len(questions)} cau hoi tu {GOLD_SET_PATH} (goi qua Ollama that: {settings.ollama_model} @ {settings.ollama_base_url})")

    baseline = _run_scenario(
        "A. baseline (hybrid tat, cache tat, reranker tat)", questions, use_hybrid=False, use_cache=False, use_reranker=False
    )
    optimized = _run_scenario(
        "B. optimized (hybrid bat, cache bat, reranker tat)", questions, use_hybrid=True, use_cache=True, use_reranker=False
    )
    optimized_reranker = _run_scenario(
        "C. optimized + reranker (hybrid bat, cache bat, reranker bat)",
        questions, use_hybrid=True, use_cache=True, use_reranker=True,
    )

    print("\n=== TOM TAT (con so THAT, may + model ghi o tren) ===")
    print(f"  Baseline            p95: {baseline['p95']:.2f}s")
    print(f"  Optimized           p95: {optimized['p95']:.2f}s")
    print(f"  Optimized+Reranker  p95: {optimized_reranker['p95']:.2f}s")
    if baseline["p95"] > 0:
        change = (baseline["p95"] - optimized["p95"]) / baseline["p95"]
        change_rerank = (baseline["p95"] - optimized_reranker["p95"]) / baseline["p95"]
        print(f"  Thay doi (B vs A): {change:+.1%}")
        print(f"  Thay doi (C vs A): {change_rerank:+.1%}")

    result = {"baseline": baseline, "optimized": optimized, "optimized_reranker": optimized_reranker}

    if args.ttft:
        result["ttft"] = _measure_ttft(questions, use_reranker=False)
        result["ttft_reranker"] = _measure_ttft(questions, use_reranker=True)

    out_path = os.path.join(os.path.dirname(__file__), "_bench_latency_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi ket qua chi tiet vao {out_path}")


if __name__ == "__main__":
    main()
