"""
PDF loader thay the PyPDFLoader mac dinh, xu ly 2 truong hop rui ro da xac
nhan bang thuc nghiem (xem docs/engineering/reports/case6-test-oracle-report.md):

1. PDF nhieu cot: PyPDFLoader/pypdf mac dinh doc xen ke text theo do cao dong
   tren toan trang, lam gop 2 cot thanh 1 cau vo nghia (do thuc te: similarity
   0.261 so voi ban goc). Module nay detect layout nhieu cot qua khoang trong
   trong phan bo toa do x cua tu, roi doc tung cot rieng theo dung thu tu.
2. PDF scan anh (khong co text layer): detect qua so tu/ky tu trich xuat duoc
   qua thap, fallback OCR bang pytesseract tren anh render cua trang.

Dung pdfplumber cho ca 2 viec (trich xuat co toa do + render anh de OCR) -
khong can them poppler/PyMuPDF, chi can pdfplumber + pytesseract + Pillow
(+ binary he thong `tesseract`, xem requirements/base.txt).
"""
from __future__ import annotations

import pdfplumber
from langchain_core.documents import Document

try:
    import pytesseract
except ImportError:  # pragma: no cover - chi thieu khi chua cai du dependency
    pytesseract = None

# Nguong quyet dinh - da hieu chinh dua tren do thuc nghiem tren fixture that
# (xem tests/test_pdf_loader.py va case6-test-oracle-report.md). Coi la diem
# khoi dau, can tinh chinh lai khi co them tai lieu PDF that da dang hon.
#
# Luu y quan trong: KHONG dung % chieu rong trang de xac dinh gutter cot -
# trang A4 rong ~595pt, gutter that thuong chi ~20-45pt (~4-8% chieu rong),
# trong khi khoang cach giua 2 tu binh thuong tren 1 dong chi ~2-10pt. Vi vay
# tin hieu dang tin cay hon la SO SANH gap lon nhat voi cac gap con lai (phai
# noi bat han, khong chi la gap lon nhat trong 1 phan bo deu), ket hop 1
# nguong tuyet doi toi thieu.
SCANNED_MIN_WORDS = 5  # duoi muc nay coi la khong co text layer thuc
COLUMN_MIN_GAP_ABS = 20  # gap ung vien phai >= 20pt (word-spacing binh thuong hiem khi vuot qua muc nay)
COLUMN_GAP_DOMINANCE_RATIO = 2.5  # gap lon nhat phai >= 2.5x gap lon nhi, de la 1 buoc nhay ro rang
COLUMN_MIN_SIDE_RATIO = 0.15  # moi cot phai co >= 15% tong so tu, tranh flag nham
COLUMN_GAP_EDGE_MARGIN = 0.15  # bo qua khoang trong qua gan mep trang (khong phai cot that)


def _words_to_text(words: list[dict]) -> str:
    """Gop danh sach tu (co x0/top) thanh text nhieu dong, giu dung thu tu
    doc: nhom theo dong (top gan nhau), noi tu trong dong theo x0 tang dan."""
    ws = sorted(words, key=lambda w: (round(w["top"]), w["x0"]))
    lines: list[str] = []
    cur_top = None
    cur_line: list[dict] = []
    for w in ws:
        t = round(w["top"])
        if cur_top is None or abs(t - cur_top) <= 3:
            cur_line.append(w)
            cur_top = cur_top if cur_top is not None else t
        else:
            lines.append(" ".join(x["text"] for x in sorted(cur_line, key=lambda x: x["x0"])))
            cur_line = [w]
            cur_top = t
    if cur_line:
        lines.append(" ".join(x["text"] for x in sorted(cur_line, key=lambda x: x["x0"])))
    return "\n".join(lines)


def _detect_column_split(words: list[dict], page_width: float) -> float | None:
    """Tra ve toa do x de tach 2 cot neu phat hien layout 2 cot ro rang,
    None neu la layout 1 cot binh thuong (khong nen ep tach)."""
    if not words:
        return None
    xs = sorted(set(round(w["x0"]) for w in words))
    if len(xs) < 3:
        return None
    gaps = sorted(
        ((xs[i + 1] - xs[i], xs[i], xs[i + 1]) for i in range(len(xs) - 1)),
        key=lambda g: g[0],
        reverse=True,
    )
    gap_width, gap_start, gap_end = gaps[0]
    second_gap_width = gaps[1][0] if len(gaps) > 1 else 0
    split_x = (gap_start + gap_end) / 2

    if gap_width < COLUMN_MIN_GAP_ABS:
        return None  # gap qua nho, chi la khoang cach tu binh thuong
    if second_gap_width > 0 and gap_width < second_gap_width * COLUMN_GAP_DOMINANCE_RATIO:
        return None  # khong noi bat ro rang so voi cac gap con lai -> khong chac la gutter cot
    if split_x < page_width * COLUMN_GAP_EDGE_MARGIN or split_x > page_width * (1 - COLUMN_GAP_EDGE_MARGIN):
        return None  # khoang trong nam sat mep trang, khong phai giua 2 cot

    left = [w for w in words if w["x0"] < split_x]
    right = [w for w in words if w["x0"] >= split_x]
    if not left or not right:
        return None
    min_side = min(len(left), len(right)) / len(words)
    if min_side < COLUMN_MIN_SIDE_RATIO:
        return None  # 1 ben qua it tu, co the chi la 1 tu lac vi tri, khong phai cot that

    return split_x


def _extract_page(page: "pdfplumber.page.Page") -> tuple[str, str]:
    """Tra ve (noi_dung, phuong_phap). phuong_phap: native | multi_column_reordered | ocr."""
    words = page.extract_words()

    if len(words) < SCANNED_MIN_WORDS:
        if pytesseract is None:
            return "", "ocr_unavailable"
        image = page.to_image(resolution=200).original
        text = pytesseract.image_to_string(image, lang="eng+vie") if _has_vie_lang() else pytesseract.image_to_string(image)
        return text, "ocr"

    split_x = _detect_column_split(words, float(page.width))
    if split_x is None:
        return page.extract_text() or "", "native"

    left = [w for w in words if w["x0"] < split_x]
    right = [w for w in words if w["x0"] >= split_x]
    text = _words_to_text(left) + "\n\n" + _words_to_text(right)
    return text, "multi_column_reordered"


_VIE_LANG_CHECKED = None


def _has_vie_lang() -> bool:
    """Kiem tra goi ngon ngu 'vie' cua Tesseract co duoc cai khong (tranh loi
    'Failed loading language vie' tren may chua cai goi ngon ngu Tieng Viet)."""
    global _VIE_LANG_CHECKED
    if _VIE_LANG_CHECKED is None:
        try:
            _VIE_LANG_CHECKED = "vie" in pytesseract.get_languages(config="")
        except Exception:
            _VIE_LANG_CHECKED = False
    return _VIE_LANG_CHECKED


def load_pdf(path: str) -> list[Document]:
    """Thay the truc tiep cho PyPDFLoader(path).load() trong app/ingest.py -
    cung tra ve list[Document] 1 phan tu/trang, nhung xu ly them 2 case rui ro
    da xac nhan bang test oracle (Case 6)."""
    documents = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text, method = _extract_page(page)
            documents.append(
                Document(
                    page_content=text,
                    metadata={"page": i, "extraction_method": method},
                )
            )
    return documents
