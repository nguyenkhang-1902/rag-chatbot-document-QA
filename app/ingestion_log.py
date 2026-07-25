"""
Case 7: tai lieu thieu / sai / loi. 2 co che (2026-07-23, xem
docs/engineering/reports/case-studies/case-07-tai-lieu-thieu-sai-loi.md):

  1. Ingestion log bat buoc - moi lan chay ingest() ghi 1 dong JSON (JSONL,
     khong ghi de) vao ingestion_log_path, liet ke so file thanh cong/that
     bai kem ly do - khong de loi "am tham" bien mat.
  2. Coverage check - so TOAN BO file thuc te tren dia (moi dinh dang,
     khong chi dinh dang ho tro) voi manifest da ingest, phat hien ca file
     dinh dang khong ho tro (bi bo qua am tham neu khong co buoc nay) lan
     file dang ho tro nhung chua/khong ingest duoc thanh cong.

Buoc 3 (schema/format validation truoc ingest, reject file rong/corrupt) da
tan dung duoc mot phan qua co che try/except trong app/ingest.py (file loi
parse duoc bat va ghi vao "failures" thay vi lam crash ca dot ingest, xem
_load_documents_safely trong app/ingest.py). Buoc 4 (sampling review dinh
ky) - CHUA implement, de danh khi co bo cau hoi eval on dinh hon.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def append_ingestion_log_entry(entry: dict, log_path: str) -> None:
    """Ghi 1 dong JSON (JSONL) vao log - CHI append, khong ghi de - giu lai
    lich su tat ca cac lan ingest truoc do de tra cuu khi can."""
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_log_entry(report: dict, failures: list[dict]) -> dict:
    """Ghep report tra ve tu ingest() voi danh sach file loi thanh 1 dong
    log hoan chinh, kem timestamp UTC."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **report,
        "failures": failures,
    }


def check_coverage(root_dir: str, manifest: dict, loader_registry: dict) -> dict:
    """So TOAN BO file thuc te tren dia (khong chi dinh dang ho tro) voi
    manifest da ingest thanh cong. Tra ve 3 nhom:
      - covered: da co trong manifest (ingest thanh cong it nhat 1 lan).
      - unsupported_format: dinh dang khong nam trong loader_registry - se
        bi bo qua VINH VIEN neu khong co buoc nay de phat hien (case 07
        muc tieu chinh: "khong tu biet thieu").
      - not_yet_ingested: dinh dang ho tro nhung CHUA co trong manifest -
        co the la file moi chua kip ingest, hoac file da that bai parse o
        lan truoc (xem "failures" trong ingestion log de biet ly do)."""
    covered, unsupported, not_yet = [], [], []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue  # bo qua file an he thong (.ingest_manifest.json, .dedup_log.json,...)
            ext = os.path.splitext(filename)[1].lower()
            file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(file_path, root_dir).replace(os.sep, "/")
            if ext not in loader_registry:
                unsupported.append(rel_path)
            elif rel_path in manifest:
                covered.append(rel_path)
            else:
                not_yet.append(rel_path)
    return {
        "covered": covered,
        "unsupported_format": unsupported,
        "not_yet_ingested": not_yet,
    }
