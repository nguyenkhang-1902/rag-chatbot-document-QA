"""
Case 3 (dữ liệu đặt sai thư mục) + Case 10 (filename/content không khớp):
phân loại phòng ban (department) tu NOI DUNG van ban, dung de so sanh voi
department suy tu PATH (case 3) hoac tu FILENAME (case 10).

Quyet dinh thiet ke (2026-07-23, xem docs/engineering/reports/case-studies/
case-03-sai-thu-muc.md): dung bo tu khoa (keyword scoring) THUAN, KHONG
dung LLM/embedding - corpus tieng Viet noi bo co tu vung dac trung ro rang
theo phong ban (vd "code review"/"merge request" chi xuat hien trong tai
lieu engineering, "hoa don"/"tam ung" chi xuat hien trong tai lieu finance).
Da verify tren 6 file THAT trong data/raw/ (xem tests/test_dept_classifier.py)
- classifier phai doan dung department cho ca 6 file truoc khi dung lam co
che flag, tranh flag sai tren chinh du lieu that dang dung.

Gioi han can biet: day la phan loai o muc DEPARTMENT (4 nhom lon: hr,
finance, legal, engineering), KHONG phai phan loai TOPIC con trong cung 1
department (vd "nghi phep" vs "danh gia hieu suat" deu la hr) - xem case-10
muc "Gioi han".
"""
from __future__ import annotations

import re

# Tu khoa dac trung cho tung department - chon tu chinh von tu THAT da xuat
# hien trong data/raw/*/*.md (khong doan suong), uu tien cum tu dai/dac thu
# hon la tu don de giam nham lan (vd "hop dong lao dong" xuat hien o ca hr
# lan cac tai lieu khac trich dan luat, nhung "tuyen dung"/"thu viec"/
# "onboarding" thi chi dac trung cho hr).
DEPARTMENT_KEYWORDS: dict[str, list[str]] = {
    "hr": [
        "onboarding", "buddy", "phòng nhân sự", "quản lý trực tiếp",
        "nhân viên mới", "phụ cấp thâm niên", "thưởng chuyên cần",
        "phiếu lương", "hòa nhập", "chào mừng", "hành kinh", "nuôi con nhỏ",
        "làm việc từ xa", "check-in",
    ],
    "finance": [
        "chi tiêu nội bộ", "chứng từ thanh toán", "hóa đơn", "hoá đơn",
        "tạm ứng", "công tác phí", "phụ cấp lưu trú", "kiểm kê tài sản",
        "quyết toán", "định mức chi", "ngân sách", "chi hội nghị",
        "chế độ tiếp khách", "ban giám đốc phê duyệt",
    ],
    "legal": [
        "quốc hội", "trong bộ luật này", "được hiểu như sau",
        "người sử dụng lao động là", "người lao động là", "nghị quyết",
        "thông qua ngày", "hiệu lực thi hành", "phạm vi điều chỉnh",
        "đối tượng áp dụng", "giải thích từ ngữ",
    ],
    "engineering": [
        "code review", "merge request", "pull request", "reviewer",
        "maintainer", "codebase", "commit", "kỹ sư", "slo", "backend",
        "frontend", "edge case", "unblock",
    ],
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def score_departments(text: str) -> dict[str, int]:
    """Dem so lan xuat hien (khong phan biet hoa/thuong) cua tu khoa moi
    department trong text. Tra ve dict department -> tong so lan match."""
    normalized = _normalize(text)
    scores = {}
    for dept, keywords in DEPARTMENT_KEYWORDS.items():
        scores[dept] = sum(normalized.count(kw) for kw in keywords)
    return scores


def predicted_department(text: str) -> tuple[str | None, dict[str, int]]:
    """Tra ve (department co diem cao nhat, toan bo scores). None neu
    khong co tu khoa nao match (khong du tin hieu de ket luan, KHONG nen
    coi la mismatch trong truong hop nay - thieu tin hieu khac voi co tin
    hieu trai nguoc)."""
    scores = score_departments(text)
    max_score = max(scores.values())
    if max_score == 0:
        return None, scores
    # Neu nhieu department dong diem cao nhat -> khong du ro rang de ket luan
    top = [dept for dept, s in scores.items() if s == max_score]
    if len(top) > 1:
        return None, scores
    return top[0], scores
