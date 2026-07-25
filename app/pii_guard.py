"""
PII guard: phat hien thong tin ca nhan nhay cam (email, so dien thoai VN,
so CCCD/CMND) trong tai lieu ingest - neu ingest tho du lieu chua loc (vd
ticket ho tro con nguyen email/SDT khach hang), RAG co the vo tinh trich
dan lai thong tin nhay cam khi tra loi cau hoi khong lien quan (xem
docs/engineering/reports/technical-reports/risk-assessment-report.md muc
4 - rui ro nay truoc day CHUA duoc xu ly, tach rieng khoi injection_guard.py
vi ban chat rui ro khac nhau - injection la noi dung TAN CONG, PII la du
lieu RO RI, xu ly/uu tien khac nhau).

Rule-based, cung nguyen tac injection_guard.py. Email/SDT co format du dac
trung de nhan dang truc tiep. Rieng CCCD/CMND (chuoi 9-12 chu so) CHI flag
khi co TU KHOA NGU CANH gan ben (CCCD/CMND/căn cước/chứng minh) - tranh
nham voi cac chuoi so rat pho bien khac trong van ban that (so dieu luat,
ma van ban, ngay thang, muc tien...), giong nguyen tac "can tin hieu ro
rang, khong chi doan mo ho" da dung o dept_classifier.py."""
from __future__ import annotations

import hashlib
import json
import os
import re

EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_PATTERN = re.compile(r"\b0(3|5|7|8|9)\d{8}\b")
ID_CONTEXT_PATTERN = re.compile(
    r"(CCCD|CMND|căn cước|chứng minh nhân dân)[^\d]{0,20}(\d[\d\s]{7,13}\d)",
    re.IGNORECASE,
)


def _mask(value: str) -> str:
    """Che bot gia tri that truoc khi ghi vao flag log - tranh chinh file
    flag lai tro thanh 1 noi ro ri PII moi (chi giu du de nguoi review nhan
    ra loai/ngu canh, khong can gia tri day du)."""
    value = value.strip()
    if len(value) <= 4:
        return "*" * len(value)
    return value[:2] + "*" * (len(value) - 4) + value[-2:]


def check_pii(rel_path: str, text: str) -> dict | None:
    """Quet email/SDT/so CCCD-CMND (co ngu canh) trong text. Tra ve flag
    kem danh sach match DA CHE (xem _mask), None neu khong co gi."""
    matches = []
    for m in EMAIL_PATTERN.finditer(text):
        matches.append({"type": "email", "masked_value": _mask(m.group(0))})
    for m in PHONE_PATTERN.finditer(text):
        matches.append({"type": "phone", "masked_value": _mask(m.group(0))})
    for m in ID_CONTEXT_PATTERN.finditer(text):
        matches.append({"type": "id_number", "masked_value": _mask(m.group(2))})

    if not matches:
        return None

    return {
        "path": rel_path,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "matches": matches,
    }


def find_pii_flags(documents: dict[str, str]) -> list[dict]:
    flags = []
    for rel_path, text in documents.items():
        flag = check_pii(rel_path, text)
        if flag:
            flags.append(flag)
    return flags


def append_pii_flags(flags: list[dict], flag_path: str) -> int:
    """Cung nguyen tac 'flag + note theo hash' da dung o case 03/08/10/11 -
    hash khong doi thi khong canh bao lai."""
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
