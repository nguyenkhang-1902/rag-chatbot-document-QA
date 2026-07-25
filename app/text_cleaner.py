"""
Case 1: du lieu rac (navigation menu, footer, cookie banner, artifact dinh
dang). Buoc 1 (parser hieu cau truc) da co san qua loader rieng tung dinh
dang (TextLoader/Docx2txtLoader/pdf_loader). Module nay lam buoc 2: rule-
based cleaning SAU KHI extract - khong dung model, gan nhu mien phi.

2 co che (2026-07-23, xem docs/engineering/reports/case-studies/
case-01-du-lieu-rac.md):
  1. normalize_whitespace(text): chuan hoa dong trong/khoang trang thua,
     loai ky tu dieu khien khong in duoc.
  2. detect_boilerplate_lines(...): tim dong VAN BAN Y HET NHAU lap lai o
     nhieu file KHAC NHAU (dau hieu boilerplate - vd dong "© 2026 Cong ty..."
     lap lai o footer moi file) - so sanh toan corpus dang ingest, khong
     can biet truoc danh sach boilerplate.

Buoc 3-4 (KenLM perplexity filtering, LLM-as-judge coherence) - da danh gia
la khong can o quy mo du an nay (xem case-06 quyet dinh tuong tu ve chi phi
LLM-as-judge), CHUA implement.
"""
from __future__ import annotations

import re

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")

# Dong duoc coi la "co the la boilerplate" phai du dai toi thieu (tranh coi
# dong trong/dau gach ngan la boilerplate) nhung khong qua dai (boilerplate
# thuc te - nav/footer/disclaimer - thuong la 1 dong ngan, doan van dai
# giong het nhau giua nhieu file KHONG THE la trung hop ngau nhien, nhung
# cung khong phai muc tieu cua buoc nay - do la viec cua Case 8 dedup).
MIN_BOILERPLATE_LINE_LEN = 8
MAX_BOILERPLATE_LINE_LEN = 200

# Dong CHI gom ky tu cu phap markdown (bang, gach ngang phan cach, list rong)
# khong duoc coi la ung vien boilerplate du co lap lai nhieu file - day la
# cau truc dinh dang hop le (vd hang phan cach bang "|---|---|"), khong
# phai rac.
_SYNTAX_ONLY_RE = re.compile(r"^[\s\-\|:=_*#>]+$")


def normalize_whitespace(text: str) -> str:
    """Loai ky tu dieu khien khong in duoc, chuan hoa CRLF->LF, gop 3+ dong
    trong lien tiep thanh 2 (1 dong trong ngan cach), xoa khoang trang cuoi
    dong. KHONG dong tu ngu nghia noi dung - chi don dep dinh dang."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHARS_RE.sub("", text)
    text = TRAILING_SPACE_RE.sub("\n", text)
    text = MULTI_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def detect_boilerplate_lines(
    documents: dict[str, str], min_doc_count: int = 3, min_doc_fraction: float = 0.5
) -> set[str]:
    """Tim cac dong (normalize whitespace, so sanh nguyen van sau khi
    strip) xuat hien trong NHIEU FILE KHAC NHAU - dau hieu boilerplate
    (nav/footer/cookie banner lap lai). Can it nhat min_doc_count file VA
    it nhat min_doc_fraction ty le tong so file - tranh flag nham khi corpus
    qua nho (vd chi 2 file, ca 2 cung noi ve luong thi cau "Moi thac mac
    lien he Phong Nhan su" co the trung ngau nhien ma khong phai boilerplate
    that)."""
    if len(documents) < min_doc_count:
        return set()

    line_to_sources: dict[str, set[str]] = {}
    for source, text in documents.items():
        seen_in_this_doc = set()
        for line in text.splitlines():
            stripped = line.strip()
            if not (MIN_BOILERPLATE_LINE_LEN <= len(stripped) <= MAX_BOILERPLATE_LINE_LEN):
                continue
            if _SYNTAX_ONLY_RE.match(stripped):
                continue
            if stripped in seen_in_this_doc:
                continue  # dem 1 lan/file, tranh 1 file lap dong nhieu lan tu lam sai ty le
            seen_in_this_doc.add(stripped)
            line_to_sources.setdefault(stripped, set()).add(source)

    threshold = max(min_doc_count, int(len(documents) * min_doc_fraction))
    return {line for line, sources in line_to_sources.items() if len(sources) >= threshold}


def strip_boilerplate(text: str, boilerplate_lines: set[str]) -> str:
    """Xoa cac dong khop chinh xac (sau strip) voi boilerplate_lines da
    phat hien. Giu nguyen dong trong de khong lam dinh 2 doan lai voi nhau."""
    if not boilerplate_lines:
        return text
    kept_lines = [
        line for line in text.splitlines() if line.strip() not in boilerplate_lines
    ]
    return "\n".join(kept_lines)


def clean_corpus(documents: dict[str, str]) -> dict[str, str]:
    """Ham tien loi: normalize_whitespace tung file, detect + strip
    boilerplate toan corpus, roi normalize lai lan nua (xoa boilerplate co
    the de lai dong trong thua)."""
    normalized = {source: normalize_whitespace(text) for source, text in documents.items()}
    boilerplate = detect_boilerplate_lines(normalized)
    if not boilerplate:
        return normalized
    return {
        source: normalize_whitespace(strip_boilerplate(text, boilerplate))
        for source, text in normalized.items()
    }
