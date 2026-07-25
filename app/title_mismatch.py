"""
Case 10: ten file/tieu de dung nhung noi dung ben trong khac hoan toan
(loi save nham, copy nham, hoac co y cay loi test).

Khac voi Case 3 (dir_mismatch.py - so department suy tu PATH voi department
suy tu NOI DUNG, chi bat duoc mismatch o muc 4 nhom lon: hr/finance/legal/
engineering): case nay so TIEU DE (H1 dau tien trong file) voi NOI DUNG BEN
TRONG cua CHINH file do - bat duoc ca truong hop doi TOPIC trong CUNG 1
department (vd file ten "chinh-sach-nghi-phep.md" nhung noi dung thuc te la
danh gia hieu suat - ca 2 deu la "hr" nen Case 3 se KHONG bat duoc, nhung
Case 10 bat duoc vi tieu de "nghi phep" khong khop noi dung).

Co che (2026-07-23, xem docs/engineering/reports/case-studies/
case-10-filename-content-khong-khop.md): lay tieu de H1 dau tien, tach tu
khoa co nghia (bo stopword tieng Viet pho bien + tu qua ngan), tinh ty le
bao nhieu % tu khoa tieu de con xuat hien trong phan than bai. Ty le qua
thap -> flag. KHONG dung LLM/embedding - thuan keyword overlap, da verify
tren corpus that (xem tests/test_title_mismatch.py) de chon nguong hop ly.

Gioi han can biet: chi bat duoc khi tieu de va noi dung dung TU VUNG khac
nhau ro ret (vd sai hoan toan chu de). KHONG bat duoc truong hop dien dat
lai bang tu dong nghia (vd tieu de "nghi phep" nhung than bai toan dung tu
"ngày phép" - can embedding/LLM moi bat duoc muc do nay, ngoai pham vi
quyet dinh chi phi da chot o case 06/11).
"""
from __future__ import annotations

import hashlib
import json
import os
import re

STOPWORDS = {
    "và", "của", "các", "cho", "là", "trong", "được", "về", "này", "có",
    "những", "một", "với", "để", "khi", "theo", "từ", "tại", "đến", "trên",
    "hay", "hoặc", "như", "đã", "sẽ", "không", "vẫn", "cũng", "còn", "nếu",
    "công", "ty", "tnhh", "bản", "dịch", "tiếng", "việt", "số", "trích",
    "lược",
}

MIN_TITLE_KEYWORDS = 2
MISMATCH_OVERLAP_THRESHOLD = 0.34


def extract_title(text: str) -> str | None:
    """Lay dong H1 dau tien (bat dau bang '# ') trong file - quy uoc tieu
    de chuan cua toan bo file .md trong data/raw/."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return None


def _keywords(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def check_title_content_mismatch(rel_path: str, text: str) -> dict | None:
    """So tu khoa trong tieu de H1 voi phan THAN BAI (text sau dong tieu
    de, tranh tu-so-voi-chinh-no). Tra ve None neu: khong co tieu de H1,
    tieu de qua it tu khoa co nghia (< MIN_TITLE_KEYWORDS - khong du de ket
    luan), hoac ty le overlap dat nguong."""
    title = extract_title(text)
    if not title:
        return None

    keywords = _keywords(title)
    if len(keywords) < MIN_TITLE_KEYWORDS:
        return None

    body = text.split(title, 1)[-1] if title in text else text
    body_lower = body.lower()
    matched = {kw for kw in keywords if kw in body_lower}
    overlap_ratio = len(matched) / len(keywords)

    if overlap_ratio >= MISMATCH_OVERLAP_THRESHOLD:
        return None

    return {
        "path": rel_path,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "title": title,
        "title_keywords": sorted(keywords),
        "matched_keywords": sorted(matched),
        "overlap_ratio": round(overlap_ratio, 3),
    }


def find_title_content_mismatches(documents: dict[str, str]) -> list[dict]:
    flags = []
    for rel_path, text in documents.items():
        flag = check_title_content_mismatch(rel_path, text)
        if flag:
            flags.append(flag)
    return flags


def append_title_mismatch_flags(flags: list[dict], flag_path: str) -> int:
    """Cung nguyen tac 'flag + note theo hash' da dung o case 03/08/11 -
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
