"""Backup dinh ky thu muc Chroma persist (settings.chroma_path) ra 1 noi
khac - checklist tang 2 "Chien luoc backup thu muc Chroma persist ... phong
hong dia". CHUA can replication phuc tap (Chroma khong ho tro san) - copy
dinh ky ra 1 thu muc khac (ly tuong la o dia/may khac) la du o quy mo hien
tai.

An toan khi server dang chay dong thoi: `chroma.sqlite3` duoc backup qua
SQLite Online Backup API (`sqlite3.Connection.backup()`, chuan thu vien,
khong can dependency moi) thay vi copy file tho - dam bao snapshot nhat
quan du dang co ghi/doc xen ke, khac shutil.copy co the chep trung luc file
dang duoc ghi do va ra ban backup hong. Cac file .bin/.pickle (segment HNSW
cua tung collection, xem chroma_db/<uuid>/) duoc copy truc tiep qua
shutil.copytree - Chroma ghi de toan bo file nay moi lan thay doi (khong
ghi tung phan), nen rui ro doc trung luc ghi thap hon nhieu so voi sqlite.

Moi lan chay tao 1 thu muc con moi dat ten theo timestamp trong --dest, roi
tu dong xoa bot ban CU NHAT neu vuot --keep (mac dinh giu 7 ban gan nhat) -
tranh backup dinh ky (cron/n8n) lam day dia vo han.

Cach dung:
    python scripts/backup_chroma.py                                  (backup vao ./backups/chroma, giu 7 ban)
    python scripts/backup_chroma.py --dest D:\\backup-nk\\chroma --keep 14
    python scripts/backup_chroma.py --source chroma_db --dest /mnt/nas/chroma-backup
"""
import argparse
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import settings  # noqa: E402

DEFAULT_DEST = os.path.join(os.path.dirname(__file__), "..", "backups", "chroma")
DEFAULT_KEEP = 7
SQLITE_FILENAME = "chroma.sqlite3"


def _backup_sqlite_file(src_path: str, dest_path: str) -> None:
    """Backup 1 file .sqlite3 qua SQLite Online Backup API - an toan khi co
    tien trinh khac dang doc/ghi vao src_path cung luc (snapshot nhat quan
    tai thoi diem goi backup(), khac copy file tho co the chep phai trang
    dang duoc ghi do)."""
    src_conn = sqlite3.connect(src_path)
    dest_conn = sqlite3.connect(dest_path)
    try:
        src_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        src_conn.close()


def backup_once(source_dir: str, dest_root: str) -> str:
    """Copy toan bo source_dir (thu muc Chroma persist) sang 1 thu muc con
    MOI trong dest_root, dat ten theo timestamp hien tai. Tra ve duong dan
    thu muc backup vua tao."""
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Khong tim thay {source_dir} - chua chay ingest lan nao?")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    dest_dir = os.path.join(dest_root, f"chroma_{timestamp}")
    os.makedirs(dest_root, exist_ok=True)

    shutil.copytree(source_dir, dest_dir, ignore=shutil.ignore_patterns(SQLITE_FILENAME))

    src_sqlite = os.path.join(source_dir, SQLITE_FILENAME)
    if os.path.isfile(src_sqlite):
        _backup_sqlite_file(src_sqlite, os.path.join(dest_dir, SQLITE_FILENAME))

    return dest_dir


def _prune_old_backups(dest_root: str, keep: int) -> list[str]:
    """Xoa cac ban backup CU NHAT trong dest_root, chi giu lai `keep` ban
    gan nhat (sap xep theo TEN thu muc - ten dat theo timestamp nen sap
    theo ten = sap theo thoi gian). keep <= 0 -> KHONG xoa gi ca (an toan
    hon la coi keep=0 nghia la "xoa het", tranh 1 loi go nham --keep bien
    thanh xoa sach toan bo backup)."""
    if keep <= 0 or not os.path.isdir(dest_root):
        return []
    entries = sorted(
        name for name in os.listdir(dest_root)
        if name.startswith("chroma_") and os.path.isdir(os.path.join(dest_root, name))
    )
    to_remove = entries[:-keep] if len(entries) > keep else []
    removed = []
    for name in to_remove:
        path = os.path.join(dest_root, name)
        shutil.rmtree(path)
        removed.append(path)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=settings.chroma_path, help="Thu muc Chroma persist can backup (mac dinh settings.chroma_path)")
    parser.add_argument("--dest", default=DEFAULT_DEST, help=f"Thu muc goc chua cac ban backup (mac dinh {DEFAULT_DEST}) - NEN tro toi o dia/may khac de phong hong dia that su")
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP, help=f"So ban backup gan nhat giu lai (mac dinh {DEFAULT_KEEP}) - ban cu hon tu dong xoa")
    args = parser.parse_args()

    dest_dir = backup_once(args.source, args.dest)
    size_mb = sum(
        os.path.getsize(os.path.join(dirpath, f))
        for dirpath, _, filenames in os.walk(dest_dir)
        for f in filenames
    ) / (1024 * 1024)
    print(f"Da backup {args.source} -> {dest_dir} ({size_mb:.1f} MB)")

    removed = _prune_old_backups(args.dest, args.keep)
    if removed:
        names = [os.path.basename(p) for p in removed]
        print(f"Da xoa {len(removed)} ban backup cu (giu lai {args.keep} ban gan nhat): {names}")


if __name__ == "__main__":
    main()
