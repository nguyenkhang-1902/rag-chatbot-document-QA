"""
RAGAS-lite: danh gia chat luong cau tra loi qua LLM-as-Judge (faithfulness +
answer relevance), KHONG can gold answer - khac scripts/eval_zalo_recall.py
(do Recall@k/MRR ve RETRIEVAL, can gold answer/expected_source_file).

BOI CANH: risk-assessment-report.md muc 6 truoc day CHU DONG khong dung LLM-
as-Judge cho ca 12 case cu ("chi phi thoi gian + do tin cay phan doan chu
quan khong dang so voi loi ich o quy mo du an", may khong co GPU). Phase 3
(docs/engineering/plans/2026-07-27-hardware-upgrade-benchmark-design.md) xem
lai quyet dinh do voi may moi co GPU - dung LLM-judge chay LOCAL qua Ollama
(khong goi API tra phi ngoai, giu dung tinh than "100% free/local" cua du
an) de so sanh CHAT LUONG cau tra loi giua qwen2.5:7b-instruct (default) va
qwen2.5:14b-instruct (thu nghiem).

2 CHI SO (don gian hoa tu RAGAS goc, khong dung thu vien `ragas` de tranh
them dependency nang + phai cau hinh lai cho Ollama - tu viet prompt cham
diem, cung nguyen tac "rule-based/don gian truoc" da dung xuyen suot du an):
  - Faithfulness (CO/KHONG): cau tra loi co HOAN TOAN duoc ho tro boi context
    retrieve duoc khong (khong bia dat thong tin ngoai context) - phat hien
    hallucination.
  - Answer relevance (1-5): cau tra loi co thuc su tra loi dung trong tam
    cau hoi khong (khong lac de/ne tranh) - phat hien tra loi chung chung.

JUDGE MODEL CO DINH (mac dinh qwen2.5:7b-instruct, xem --judge-model) DU
GENERATOR MODEL DOI (--generator-model) - tranh thien vi "tu cham diem minh"
(model tu danh gia cau tra loi cua chinh no) VA giu judge khong doi giua cac
lan so sanh, de chenh lech diem so phan anh dung chat luong GENERATOR, khong
phai do judge doi.

Checkpoint/resume giong eval_zalo_recall.py - ghi CHECKPOINT_PATH (rieng
theo ten generator model) sau moi CHECKPOINT_EVERY cau, chay lai se tu resume.

Chay: python scripts/eval_llm_judge.py --generator-model qwen2.5:7b-instruct --n 50
"""
import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_ollama import ChatOllama

from app.chain import format_docs, get_retriever
from app.config import settings
from app.vectorstore import get_vectorstore

GOLD_SET_PATH = os.path.join(os.path.dirname(__file__), "quality_fixtures", "gold_set_zalo.json")
DEFAULT_JUDGE_MODEL = "qwen2.5:7b-instruct"
CHECKPOINT_EVERY = 5

FAITHFULNESS_PROMPT = (
    "Ban la nguoi cham diem khach quan. Cho CONTEXT (tai lieu tham khao) va "
    "CAU TRA LOI cua mot tro ly AI, hay danh gia: cau tra loi co HOAN TOAN "
    "dua vao thong tin trong CONTEXT khong (khong bia them thong tin khong "
    "co trong context)?\n\n"
    "Chi tra loi bang dung 1 tu: \"CO\" (neu cau tra loi trung thuc voi "
    "context) hoac \"KHONG\" (neu cau tra loi co thong tin bia dat/khong co "
    "trong context).\n\n"
    "CONTEXT:\n{context}\n\n"
    "CAU TRA LOI:\n{answer}\n\n"
    "Danh gia (chi 1 tu CO/KHONG):"
)

RELEVANCE_PROMPT = (
    "Ban la nguoi cham diem khach quan. Cho CAU HOI va CAU TRA LOI, hay cham "
    "diem muc do CAU TRA LOI co thuc su tra loi dung trong tam CAU HOI "
    "(khong lac de, khong ne tranh, khong chi noi \"khong tim thay thong tin\" "
    "khi thuc ra co the tra loi duoc) theo thang diem 1-5 (1 = hoan toan "
    "khong lien quan/ne tranh, 5 = tra loi day du, dung trong tam).\n\n"
    "CAU HOI: {question}\n"
    "CAU TRA LOI: {answer}\n\n"
    "Chi tra loi bang dung 1 so nguyen tu 1 den 5:"
)


def _checkpoint_path(generator_model: str) -> str:
    safe_name = re.sub(r"[^\w-]", "_", generator_model)
    return os.path.join(os.path.dirname(__file__), "quality_fixtures", f"_llm_judge_checkpoint_{safe_name}.json")


def _load_checkpoint(path: str) -> dict:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"results": [], "next_index": 0}


def _save_checkpoint(path: str, checkpoint: dict) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _parse_faithfulness(raw: str) -> bool | None:
    text = raw.strip().upper()
    if "KHONG" in text:
        return False
    if "CO" in text:
        return True
    return None  # khong parse duoc - loai khoi thong ke, khong doan mu


def _parse_relevance(raw: str) -> int | None:
    match = re.search(r"[1-5]", raw)
    return int(match.group()) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-model", type=str, required=True, help="Model sinh cau tra loi (vd qwen2.5:7b-instruct, qwen2.5:14b-instruct)")
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help="Model cham diem, GIU CO DINH giua cac lan so sanh")
    parser.add_argument("--n", type=int, default=50, help="So cau hoi mau (random, seed co dinh)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]
    rng = random.Random(args.seed)
    sample = rng.sample(gold, min(args.n, len(gold)))
    questions = [item["question"] for item in sample]

    print(f"Generator model: {args.generator_model} | Judge model: {args.judge_model} | {len(questions)} cau hoi mau (seed={args.seed})")

    checkpoint_path = _checkpoint_path(args.generator_model)
    checkpoint = _load_checkpoint(checkpoint_path)
    start_idx = checkpoint["next_index"]
    if start_idx > 0:
        print(f"[resume] Tiep tuc tu cau {start_idx + 1}/{len(questions)} (checkpoint: {checkpoint_path})")

    store = get_vectorstore()
    retriever = get_retriever(store)
    generator_llm = ChatOllama(base_url=settings.ollama_base_url, model=args.generator_model, num_ctx=settings.ollama_num_ctx)
    judge_llm = ChatOllama(base_url=settings.ollama_base_url, model=args.judge_model, num_ctx=settings.ollama_num_ctx)

    t0 = time.time()
    for i in range(start_idx, len(questions)):
        question = questions[i]
        docs = retriever.invoke(question)
        context = format_docs(docs)
        answer = generator_llm.invoke(
            f"Ban la tro ly tra loi cau hoi dua tren tai lieu duoc cung cap. "
            f"Chi dung thong tin trong context, neu khong co thong tin hay noi ro. "
            f"Tra loi bang tieng Viet.\n\nContext:\n{context}\n\nCau hoi: {question}\nTra loi:"
        ).content

        faithful_raw = judge_llm.invoke(FAITHFULNESS_PROMPT.format(context=context, answer=answer)).content
        relevance_raw = judge_llm.invoke(RELEVANCE_PROMPT.format(question=question, answer=answer)).content

        checkpoint["results"].append({
            "question": question,
            "answer": answer,
            "faithful": _parse_faithfulness(faithful_raw),
            "relevance": _parse_relevance(relevance_raw),
        })
        checkpoint["next_index"] = i + 1

        if (i + 1) % CHECKPOINT_EVERY == 0 or (i + 1) == len(questions):
            _save_checkpoint(checkpoint_path, checkpoint)
            print(f"  ... {i + 1}/{len(questions)} cau (checkpoint da luu)")

    elapsed = time.time() - t0
    results = checkpoint["results"]
    faithful_scores = [r["faithful"] for r in results if r["faithful"] is not None]
    relevance_scores = [r["relevance"] for r in results if r["relevance"] is not None]

    faithfulness_rate = sum(faithful_scores) / len(faithful_scores) if faithful_scores else None
    avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else None

    print(f"\n=== KET QUA ({args.generator_model}, judge={args.judge_model}, n={len(results)}) ===")
    if faithfulness_rate is not None:
        print(f"Faithfulness: {faithfulness_rate:.1%} ({sum(faithful_scores)}/{len(faithful_scores)} cau, "
              f"{len(results) - len(faithful_scores)} cau judge tra loi khong parse duoc, loai khoi thong ke)")
    else:
        print("Faithfulness: khong co du lieu parse duoc")
    if avg_relevance is not None:
        print(f"Answer relevance (TB, thang 1-5): {avg_relevance:.2f} "
              f"({len(results) - len(relevance_scores)} cau khong parse duoc)")
    else:
        print("Answer relevance: khong co du lieu parse duoc")
    print(f"Thoi gian lan chay nay (khong tinh phan resume): {elapsed:.1f}s")

    summary_path = os.path.join(os.path.dirname(__file__), "quality_fixtures", "_llm_judge_summary.json")
    summary_all = []
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary_all = json.load(f)
    summary_all.append({
        "generator_model": args.generator_model,
        "judge_model": args.judge_model,
        "n": len(results),
        "faithfulness_rate": faithfulness_rate,
        "avg_relevance": avg_relevance,
        "elapsed_s": elapsed,
    })
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_all, f, ensure_ascii=False, indent=2)
    print(f"\nDa ghi tong hop vao {summary_path}")


if __name__ == "__main__":
    main()
