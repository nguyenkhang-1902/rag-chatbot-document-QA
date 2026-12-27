"""
So sanh Recall@k/MRR cua BM25 khi TOKENIZE co them buoc word segmentation
tieng Viet that (ghep am tiet thanh tu co nghia, vd "hoc" + "may" ->
"hoc_may") SO VOI tokenize() hien tai cua app/hybrid_retriever.py (chi tach
theo \\w+ sau khi bo dau/lowercase - moi AM TIET la 1 token rieng, khong
biet "hoc may" la 1 cum tu). Xem checklist tang 3 "Retrieval" (2026-09-18
full pipeline checklist, muc "Word segmentation that cho BM25") - day la
buoc BENCHMARK truoc khi quyet dinh co doi tokenize() that hay khong.

CHI test rieng BM25 (khong dung embedding/dense) - dung LAI gold set + tai
lieu nho co san cua case04 (18 cau hoi / so-tay-nhan-vien-tong-hop.md, xem
eval_large_doc_recall.py) vi khong can tai BGE-m3 (nhanh, chay duoc ca
trong sandbox, khong can may that co GPU/mang).

Can cai pyvi truoc (thu vien tach tu tieng Viet nhe, dua tren CRF, KHONG
can torch/transformer):
    pip install pyvi

Cach chay:
    python scripts/quality_fixtures/eval_word_segmentation_bm25.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_core.documents import Document  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from app.hybrid_retriever import tokenize as tokenize_baseline  # noqa: E402
from app.ingest import split_documents  # noqa: E402

try:
    from pyvi import ViTokenizer
except ImportError:
    print("Chua cai pyvi - chay `pip install pyvi` truoc.", file=sys.stderr)
    sys.exit(1)

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "fixtures", "case04_large_doc"
)
DOC_PATH = os.path.join(FIXTURE_DIR, "so-tay-nhan-vien-tong-hop.md")
GOLD_SET_PATH = os.path.join(FIXTURE_DIR, "gold_set.json")
TOP_K = 4  # trung voi settings.retriever_top_k mac dinh


def tokenize_segmented(text: str) -> list[str]:
    """Nhu tokenize_baseline() (bo dau tieng Viet + lowercase, xem
    app/hybrid_retriever.py) nhung THEM 1 buoc GHEP am tiet thanh tu co
    nghia TRUOC (qua pyvi.ViTokenizer, vd "Hoc may" -> "Hoc_may") - phai
    segment TRUOC khi bo dau, vi ViTokenizer duoc huan luyen tren van ban
    CO dau, bo dau truoc se lam no doan sai ranh gioi tu."""
    segmented = ViTokenizer.tokenize(text)
    return tokenize_baseline(segmented)


def _bm25_top_k(bm25: BM25Okapi, tokenize_fn, question: str, k: int) -> list[int]:
    scores = bm25.get_scores(tokenize_fn(question))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked[:k]


def _evaluate(name: str, tokenize_fn, chunks: list, gold_set: list, k: int) -> dict:
    bm25 = BM25Okapi([tokenize_fn(c.page_content) for c in chunks])

    hits = 0
    reciprocal_ranks = []
    for item in gold_set:
        keywords = item["expected_answer_contains"]
        top_ids = _bm25_top_k(bm25, tokenize_fn, item["question"], k)

        rank = None
        for pos, idx in enumerate(top_ids, start=1):
            if all(kw in chunks[idx].page_content for kw in keywords):
                rank = pos
                break

        hits += int(rank is not None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    total = len(gold_set)
    recall = hits / total
    mrr = sum(reciprocal_ranks) / total
    print(f"{name}: Recall@{k} = {hits}/{total} = {recall:.1%}, MRR = {mrr:.3f}")
    return {"name": name, "recall": recall, "mrr": mrr}


def main() -> None:
    with open(DOC_PATH, encoding="utf-8") as f:
        text = f.read()
    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]

    doc = Document(page_content=text, metadata={"source": "so-tay-nhan-vien-tong-hop.md"})
    chunks = split_documents([doc], chunk_size=800, chunk_overlap=100)
    print(f"Da chia thanh {len(chunks)} chunk, {len(gold)} cau hoi trong gold set (khong dau, giong nguoi dung go that).\n")

    r1 = _evaluate("1. Tokenize hien tai (am tiet roi)      ", tokenize_baseline, chunks, gold, TOP_K)
    r2 = _evaluate("2. Tokenize + word segmentation (pyvi)  ", tokenize_segmented, chunks, gold, TOP_K)

    print("\n=== KET LUAN ===")
    if r2["recall"] > r1["recall"] or (r2["recall"] == r1["recall"] and r2["mrr"] > r1["mrr"]):
        print("Word segmentation CAI THIEN ket qua tren gold set nho nay - dang can nhac benchmark tiep tren corpus lon (legal_real, scripts/eval_zalo_recall.py) truoc khi doi that.")
    elif r2["recall"] == r1["recall"] and r2["mrr"] == r1["mrr"]:
        print("Khong co khac biet tren gold set nho nay - can benchmark tren corpus lon hon moi ket luan duoc.")
    else:
        print("Word segmentation KHONG cai thien (hoac lam te hon) tren gold set nho nay - CHUA co ly do de doi tokenize() that.")

    print(
        "\nLUU Y: gold set nay dung cau hoi KHONG DAU (giong nguoi dung go that qua dien thoai) "
        "trong khi ViTokenizer cua pyvi duoc huan luyen tren van ban CO DAU - ket qua o cau hoi "
        "co the khong phan anh dung tiem nang that su cua word segmentation (chi ap dung tot cho "
        "phia TAI LIEU, la van ban co dau day du)."
    )


if __name__ == "__main__":
    main()
