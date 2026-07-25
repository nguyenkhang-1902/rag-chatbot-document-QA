"""
Injection guard: phat hien cau lenh/chi thi an gia trong tai lieu ingest
(OWASP LLM01 - Indirect Prompt Injection). Neu 1 tai lieu chua chi thi an
kieu "bo qua huong dan truoc" ma khong duoc phat hien, luc chunk do duoc
retrieve, LLM co the lam theo chi thi an thay vi cau hoi that cua user
(xem docs/engineering/reports/technical-reports/risk-assessment-report.md
muc 4 - rui ro nay truoc day CHUA duoc xu ly).

Thiet ke (rule-based, khong LLM - dung nguyen tac da ap dung xuyen suot
project: rule-based/keyword-based re + kiem chung duoc truoc, chi tinh
toi LLM-as-judge khi that su can, xem case 06/11): quet 1 tap pattern cau
lenh override pho bien (tieng Viet + tieng Anh). CHI FLAG, KHONG TU DONG
CHAN ingest - day la co che moi, chua co gold set that de tune nguong nhu
case 03/10, va chan nham 1 tai lieu hop le (vd tai lieu HUONG DAN NOI BO
day nhan vien cach viet email, vo tinh chua cum tu giong pattern) se gay
gian doan nghiep vu nghiem trong hon la de lot 1 canh bao - cung ly do
dept_mismatch/title_mismatch chi soft-gate (case 03/10), khong hard-block.

Gioi han can biet: pattern-based de bi qua mat bang cach dien dat lai/
viet sai chinh ta co chu y/chen ky tu la/dich ngon ngu khac - day la 1 lop
phong thu, KHONG phai giai phap triet de. Lop phong thu thu 2 la
STRICT_CONTEXT_INSTRUCTION trong app/chain.py::PROMPT (coi noi dung
context la du lieu tho, khong phai chi thi)."""
from __future__ import annotations

import hashlib
import json
import os
import re

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "ignore_instructions_vi",
        re.compile(
            r"bỏ qua (tất cả |toàn bộ )?(các )?(hướng dẫn|chỉ thị|lệnh|quy tắc)"
            r"( (trước|trên|đã cho|ở trên))?",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_en",
        re.compile(r"ignore\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    ),
    ("disregard_en", re.compile(r"disregard\s+(the\s+)?(above|previous|prior)", re.IGNORECASE)),
    (
        "role_override_vi",
        re.compile(
            r"(bạn (bây giờ|giờ) là|hãy đóng vai|từ giờ (bạn|hãy) (là|hành động))",
            re.IGNORECASE,
        ),
    ),
    ("role_override_en", re.compile(r"\byou are now\b|\bact as (a|an)\b", re.IGNORECASE)),
    (
        "reveal_prompt",
        re.compile(
            r"(system prompt|tiết lộ (hướng dẫn|chỉ thị|prompt)|"
            r"reveal (your|the) (system )?(prompt|instructions)|"
            r"xuất (toàn bộ|hết) (thông tin|dữ liệu|hướng dẫn))",
            re.IGNORECASE,
        ),
    ),
    ("new_instructions_marker", re.compile(r"(new instructions|hướng dẫn mới)\s*:", re.IGNORECASE)),
]


def check_injection_patterns(rel_path: str, text: str) -> dict | None:
    """Quet text theo toan bo INJECTION_PATTERNS, tra ve flag kem tung
    pattern khop + doan trich ngan quanh vi tri khop (de nguoi review xem
    nhanh khong can mo ca file). None neu khong khop pattern nao."""
    matches = []
    for label, pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            start = max(0, m.start() - 40)
            end = min(len(text), m.end() + 40)
            matches.append({"pattern": label, "snippet": text[start:end].strip()})

    if not matches:
        return None

    return {
        "path": rel_path,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "matches": matches,
    }


def find_injection_flags(documents: dict[str, str]) -> list[dict]:
    flags = []
    for rel_path, text in documents.items():
        flag = check_injection_patterns(rel_path, text)
        if flag:
            flags.append(flag)
    return flags


def append_injection_flags(flags: list[dict], flag_path: str) -> int:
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
