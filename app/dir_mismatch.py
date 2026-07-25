"""
Case 3: dữ liệu đặt sai thư mục. So department suy từ PATH (thư mục cha
đầu tiên trong rel_path, vd "hr" trong "hr/chinh-sach-luong.md") với
department suy từ NỘI DUNG (app.dept_classifier). Soft gate — KHÔNG chặn
ingest, chỉ cảnh báo + ghi lại quyết định, dùng chung cơ chế "flag + note
theo hash, không cảnh báo lại nếu hash không đổi" đã chốt ở refinement
case 03 (xem docs/engineering/reports/case-studies/case-03-sai-thu-muc.md).

Quan trọng: KHÔNG flag khi content_department là None (không đủ tín hiệu
từ khoá để kết luận) - thiếu tín hiệu khác với có tín hiệu TRÁI NGƯỢC. Chỉ
flag khi classifier có đủ tin cậy để đoán ra 1 department RÕ RÀNG KHÁC với
path.
"""
from __future__ import annotations

import hashlib
import json
import os

from app.dept_classifier import DEPARTMENT_KEYWORDS, predicted_department


def check_department_mismatch(rel_path: str, text: str) -> dict | None:
    """Tra ve 1 dict mo ta mismatch neu phat hien, None neu khop hoac khong
    du tin hieu de ket luan. path_department lay tu thu muc cha dau tien
    trong rel_path - neu thu muc do khong nam trong DEPARTMENT_KEYWORDS
    (vd file nam o root, khong thuoc department nao) thi bo qua, khong xet."""
    parts = rel_path.replace(os.sep, "/").split("/")
    if len(parts) < 2:
        return None
    path_department = parts[0]
    if path_department not in DEPARTMENT_KEYWORDS:
        return None

    content_department, scores = predicted_department(text)
    if content_department is None or content_department == path_department:
        return None

    return {
        "path": rel_path,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "path_department": path_department,
        "content_department": content_department,
        "scores": scores,
    }


def find_department_mismatches(documents: dict[str, str]) -> list[dict]:
    """documents: {rel_path: full_text}. Tra ve list cac mismatch phat hien
    duoc (bo qua file khong flag)."""
    flags = []
    for rel_path, text in documents.items():
        flag = check_department_mismatch(rel_path, text)
        if flag:
            flags.append(flag)
    return flags


def append_department_flags(flags: list[dict], flag_path: str) -> int:
    """Ghi cac mismatch moi vao file JSON (khong ghi trung). Dedup key la
    (path, content_hash) - dung nguyen tac da chot o refinement case 03:
    hash khong doi -> khong canh bao lai (tranh 'warning fatigue' cho file
    da duoc nguoi dung xac nhan giu nguyen); hash doi -> flag lai tu dau,
    KHONG tu ke thua quyet dinh cu. Tra ve so flag moi thuc su duoc them."""
    existing: dict[str, dict] = {}
    if os.path.isfile(flag_path):
        with open(flag_path, encoding="utf-8") as f:
            existing = {item["key"]: item for item in json.load(f)}

    added = 0
    for flag in flags:
        key = f"{flag['path']}|{flag['content_hash']}"
        if key not in existing:
            existing[key] = {"key": key, "status": "pending_review", **flag}
            added += 1

    parent = os.path.dirname(flag_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(flag_path, "w", encoding="utf-8") as f:
        json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
    return added
