"""
Kiem tra nhanh: trong so 447 van ban "bat buoc" ma gold set Zalo Legal Text
Retrieval can (793 cap qrels tro toi), bao nhieu file da THAT SU nam trong
Chroma (da ingest xong) - de biet chac chan truoc khi chay eval_zalo_recall.py,
khong con phai doan mo nhu lan truoc (phat hien thuc te: co luc chi 96/447
file bat buoc da vao Chroma, con lai dang cho ingest).

Doc THANG tu chroma_db/chroma.sqlite3 qua sqlite3 (KHONG qua get_vectorstore()/
Chroma() - tranh phai load model embedding that chi de kiem tra metadata,
nhanh hon nhieu va khong can BGE-m3 san sang).

Cach dung:
    python scripts/check_zalo_coverage.py
    python scripts/check_zalo_coverage.py --wait          # lap lai moi 30s cho den khi du 100%
    python scripts/check_zalo_coverage.py --wait --every 60
"""
import argparse
import json
import os
import sqlite3
import sys
import time

CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db", "chroma.sqlite3")
GOLD_SET_PATH = os.path.join(os.path.dirname(__file__), "quality_fixtures", "gold_set_zalo.json")


def _load_needed_files() -> set[str]:
    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        gold = json.load(f)["gold_set"]
    return {item["expected_source_file"] for item in gold}


def _load_ingested_legal_real_files() -> set[str]:
    if not os.path.isfile(CHROMA_DB_PATH):
        print(f"KHONG tim thay {CHROMA_DB_PATH} - chua chay ingest lan nao?", file=sys.stderr)
        return set()
    conn = sqlite3.connect(CHROMA_DB_PATH)
    try:
        rows = conn.execute(
            "select distinct string_value from embedding_metadata "
            "where key = 'source' and string_value like '%legal_real%'"
        ).fetchall()
    finally:
        conn.close()
    return {r[0].replace("legal_real/", "").replace("legal_real\\", "") for r in rows}


def check_once() -> bool:
    """In ra tinh trang coverage 1 lan. Tra ve True neu DA DU 100% file bat buoc."""
    needed = _load_needed_files()
    ingested = _load_ingested_legal_real_files()
    have = needed & ingested
    missing = needed - ingested

    pct = len(have) / len(needed) if needed else 0.0
    print(f"[{time.strftime('%H:%M:%S')}] File bat buoc da co trong Chroma: {len(have)}/{len(needed)} ({pct:.1%})")

    if missing and len(missing) <= 10:
        print(f"  Con thieu: {sorted(missing)}")
    elif missing:
        print(f"  Con thieu {len(missing)} file (vd: {sorted(missing)[:5]} ...)")

    return len(missing) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Lap lai kiem tra cho den khi du 100%% roi tu dong dung")
    parser.add_argument("--every", type=int, default=30, help="So giay giua moi lan kiem tra khi dung --wait (mac dinh 30s)")
    args = parser.parse_args()

    if not args.wait:
        done = check_once()
        if done:
            print("\n=> DA DU toan bo file bat buoc. Co the chay: python scripts/eval_zalo_recall.py --restart")
        else:
            print("\n=> CHUA du - chay tiep `python -m app.ingest data/raw` (incremental, tu dong bo qua file da xong) roi kiem tra lai.")
        sys.exit(0 if done else 1)

    print(f"Che do --wait: kiem tra moi {args.every}s cho den khi du 100%% (Ctrl+C de dung)...")
    while True:
        done = check_once()
        if done:
            print("\n=> DA DU toan bo file bat buoc. Co the chay: python scripts/eval_zalo_recall.py --restart")
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
