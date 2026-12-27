"""Ghep 2 buoc "ingest xong -> bao server reindex" thanh 1 lenh duy nhat -
sua diem yeu van hanh nghiem trong nhat trong checklist tang 6
(docs/engineering/plans/2026-09-18-full-pipeline-improvement-checklist.md):
app/ingest.py chay nhu 1 tien trinh CLI RIENG BIET, KHONG chia se RAM voi
server dang chay uvicorn (app/api.py) - tu goi refresh_bm25_corpus()/
clear_semantic_cache() trong chinh no khong co tac dung gi len server
that. Neu ai do quen goi POST /admin/reindex sau ingest, server tiep tuc
tra loi theo du lieu CU VO THOI HAN ma khong co canh bao gi (loi im lang).

Ve lau dai nen dung workflow n8n (xem checklist, "Lop dieu phoi moi - n8n")
de co UI theo doi + retry; script nay la ban thay the chay ngay duoc bang
lenh don, khong can dung them tool.

Cach dung:
    python scripts/ingest_and_reindex.py                       (ingest data/raw, reindex http://localhost:8000)
    python scripts/ingest_and_reindex.py data/raw --force       (rebuild toan bo index)
    python scripts/ingest_and_reindex.py --admin-url http://localhost:9000
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import settings  # noqa: E402
from app.ingest import ingest  # noqa: E402


def _call_reindex(admin_url: str) -> None:
    url = admin_url.rstrip("/") + "/admin/reindex"
    headers = {}
    if settings.admin_api_key is not None:
        # Server bat xac thuc qua ADMIN_API_KEY (xem app/api.py) - dinh kem
        # header, doc TU CUNG settings de khong phai truyen tay 2 noi.
        headers["X-Admin-Api-Key"] = settings.admin_api_key
    request = urllib.request.Request(url, data=b"", method="POST", headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        print(f"Da goi {url} -> {response.status} {response.read().decode('utf-8')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root_dir", nargs="?", default="data/raw", help="Thu muc du lieu can ingest (mac dinh data/raw)")
    parser.add_argument("--force", action="store_true", help="Bo qua manifest, coi moi file la moi (rebuild toan bo)")
    parser.add_argument("--admin-url", default="http://localhost:8000", help="Base URL server dang chay (mac dinh http://localhost:8000)")
    args = parser.parse_args()

    report = ingest(args.root_dir, force=args.force)
    print(
        f"Ingest xong: {report['files_loaded']} file doc "
        f"(moi: {report['files_new']}, doi: {report['files_updated']}), "
        f"{report['chunks_indexed']} chunk index, "
        f"{report['files_failed']} file loi, {report['dead_letter_count']} file dead-letter."
    )

    try:
        _call_reindex(args.admin_url)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(
            f"CANH BAO: ingest da xong nhung goi {args.admin_url}/admin/reindex THAT BAI ({exc}). "
            "Server dang chay van dung cache CU cho toi khi ban tu goi lai reindex thu cong "
            "(vd `curl -X POST {}/admin/reindex`).".format(args.admin_url.rstrip("/")),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
