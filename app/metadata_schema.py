"""
Case 2 (quen danh nhan / thieu metadata) + Case 5 (thu muc long sau).

Case 2: dinh nghia schema metadata bat buoc, suy TU DONG tu filesystem
(department = thu muc cha, source = duong dan tuong doi, updated_at =
mtime file, ingested_at = thoi diem chay ingest) - khong can nhap tay,
khong can LLM/classifier cho cac field nay (chi field KHONG suy duoc tu
path, vd "chu de nhay cam", moi can buoc 3 - chua can o quy mo hien tai).

Case 5: KHONG ep toan bo rel_path vao 1 field "department" duy nhat (vo
neu thu muc long sau hon 1 cap, vd "hr/policies/2026/file.md") - tach
department = CHI segment dau tien, phan con lai (bao nhieu cap cung duoc)
gop vao field "subpath" rieng. app/ingest.py da dung os.walk (de quy moi
cap) nen phan "recursive loader" coi nhu co san; phan con thieu (tach
subpath) la muc dich chinh cua module nay.

Xem docs/engineering/reports/case-studies/case-02-thieu-metadata.md va
case-05-thu-muc-long-sau.md.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

REQUIRED_METADATA_FIELDS = ["source", "department", "subpath", "updated_at", "ingested_at"]


def split_department_and_subpath(rel_path: str) -> tuple[str | None, str]:
    """department = segment dau tien cua rel_path (thu muc cha truc tiep
    duoi root_dir). subpath = phan con lai nguyen ven, du long bao nhieu
    cap (Case 5) - CHI parse 1 segment dau, khong co gang tach tiep cac
    cap sau (tranh code vo khi cau truc thay doi). File nam ngay o root
    (khong trong thu muc nao) -> department=None, subpath=rel_path."""
    parts = rel_path.replace(os.sep, "/").split("/")
    if len(parts) < 2:
        return None, rel_path
    return parts[0], "/".join(parts[1:])


def build_metadata(rel_path: str, file_path: str) -> dict:
    """Sinh day du metadata bat buoc cho 1 file, suy tu filesystem - mien
    phi, khong can nhap tay."""
    department, subpath = split_department_and_subpath(rel_path)
    mtime = os.path.getmtime(file_path)
    updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    ingested_at = datetime.now(timezone.utc).isoformat()
    return {
        "source": rel_path,
        "department": department,
        "subpath": subpath,
        "updated_at": updated_at,
        "ingested_at": ingested_at,
    }


def validate_metadata(metadata: dict) -> list[str]:
    """Tra ve danh sach field BAT BUOC dang thieu/rong. "department" duoc
    phep la None (file o root khong thuoc department nao la hop le) nen
    khong tinh vao danh sach thieu mien la CO mat key nay; cac field con
    lai (source/subpath/updated_at/ingested_at) phai khac rong."""
    missing = []
    for field in REQUIRED_METADATA_FIELDS:
        if field not in metadata:
            missing.append(field)
            continue
        if field == "department":
            continue  # None hop le (file o root)
        if not metadata[field]:
            missing.append(field)
    return missing
