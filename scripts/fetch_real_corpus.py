"""
Fetch corpus THAT (khong phai synthetic) o quy mo 10k+ tai lieu, chay TREN
MAY CUA BAN (khong chay duoc trong sandbox verify cua du an nay - da xac
minh bang curl: huggingface.co bi chan qua allowlist proxy trong sandbox,
tra ve "403 tu proxy sau CONNECT").

NGUON: Wikipedia tieng Viet ("wikimedia/wikipedia", config "20231101.vi")
qua thu vien `datasets` cua Hugging Face - khong can API key/dang nhap,
license CC BY-SA 4.0.

Day la nguon THU 2 (bo sung volume/da dang chu de). Nguon THU 1, quan
trong hon cho CV (co ground-truth retrieval, khong chi la van ban tho) la
Zalo AI Challenge 2021 Legal Text Retrieval (61k+ van ban luat that + 818
query that + nhan quan he lien quan that) - xem
scripts/fetch_zalo_legal_corpus.py, NEN CHAY TRUOC/CUNG script nay.

VI SAO CAN CA 2 NGUON:
  - Wikipedia: van ban THAT, da dang chu de, quy mo lon de test PIPELINE
    (chunking/dedup/dept-classify/ingest) o quy mo 10k+ THAT (khong phai
    template lap lai nhu scripts/quality_fixtures/stress_test_scale.py) -
    nhung KHONG co nhan lien quan (query-doc relevance) nen KHONG dung de
    do Recall@k that duoc.
  - Zalo Legal Text Retrieval: NHO hon nhung co nhan that (query + doc lien
    quan da gan nhan) - DAY la nguon dung de do Recall@k/MRR that cho CV
    (vd "Recall@5 tren benchmark Zalo Legal Text Retrieval that").

Ca 2 deu ghi vao thu muc RIENG (data/raw/wiki/, data/raw/legal_real/),
TACH BACH voi 4 department case-study goc (hr/finance/legal/engineering)
vi khong phai "tai lieu noi bo cong ty" that - ghi ro trong README.md cua
tung thu muc de khong nham lan khi doc lai project sau nay.

CACH DUNG (tren may ban, KHONG chay duoc trong sandbox nay):
    pip install datasets
    python scripts/fetch_real_corpus.py --n 10000 --out data/raw/wiki

Sau khi co file .md, chay ingest binh thuong:
    python -m app.ingest data/raw
"""
import argparse
import os
import re
import sys

OUTPUT_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "wiki")

LICENSE_NOTE = (
    "# Nguon: Wikipedia tieng Viet\n\n"
    "Toan bo file .md trong thu muc nay lay tu dataset `wikimedia/wikipedia`\n"
    "(config `20231101.vi`) qua thu vien Hugging Face `datasets`, giay phep\n"
    "**CC BY-SA 4.0**. Dung de stress-test pipeline ingest o quy mo that\n"
    "(volume/da dang chu de) - KHONG phai du lieu noi bo cong ty, KHONG co\n"
    "nhan relevance de do Recall@k (xem data/raw/legal_real/ cho muc dich do).\n"
)


def slugify(title: str, idx: int) -> str:
    slug = re.sub(r"[^\w\s-]", "", title, flags=re.UNICODE).strip().lower()
    slug = re.sub(r"[\s_]+", "-", slug)[:80]
    return f"{idx:05d}-{slug}.md" if slug else f"{idx:05d}.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10000, help="So bai viet can lay (mac dinh 10000)")
    parser.add_argument("--min-words", type=int, default=200, help="Bo qua bai qua ngan/stub (mac dinh 200 tu)")
    parser.add_argument("--out", type=str, default=OUTPUT_DEFAULT, help="Thu muc dich (mac dinh data/raw/wiki)")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("Thieu thu vien `datasets`. Cai bang: pip install datasets", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(LICENSE_NOTE)

    print(f"Dang stream dataset wikimedia/wikipedia (20231101.vi) - lay {args.n} bai (>= {args.min_words} tu)...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)

    written = 0
    scanned = 0
    for row in ds:
        scanned += 1
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if not title or not text:
            continue
        if len(text.split()) < args.min_words:
            continue

        dest = os.path.join(args.out, slugify(title, written))
        with open(dest, "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n{text}\n")
        written += 1

        if written % 500 == 0:
            print(f"  ... da ghi {written}/{args.n} file (quet {scanned} bai)")
        if written >= args.n:
            break

    print(f"Xong: {written} file .md ghi vao {args.out} (quet qua {scanned} bai de loc du {written} bai dat chuan).")
    print("Buoc tiep theo: python scripts/fetch_zalo_legal_corpus.py  (nguon co nhan, dung do Recall@k that)")
    print("Sau do: python -m app.ingest data/raw")


if __name__ == "__main__":
    main()
