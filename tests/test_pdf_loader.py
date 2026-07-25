"""
Test oracle cho app/pdf_loader.py, chay tren fixture co chu dich trong
tests/fixtures/case6/ (xem known_issues.json). Xac nhan:

1. PDF nhieu cot duoc doc dung thu tu (khong con xen ke 2 cot vo nghia).
2. PDF scan anh duoc OCR fallback dung, khong bi bo qua/ingest rong.
3. PDF 1 cot binh thuong KHONG bi flag nham thanh nhieu cot (tranh regression
   lam hong tai lieu binh thuong khi co gang xu ly tai lieu bat thuong).

Can fixture da duoc sinh truoc (scripts/quality_fixtures/generate_case6_fixtures.py).
Neu chua co hoac thieu dependency (pdfplumber/pytesseract/reportlab), test se
bi skip thay vi fail.
"""
import difflib
import json
import os

import pytest

pdfplumber = pytest.importorskip("pdfplumber")
pytest.importorskip("pytesseract")

from app.pdf_loader import load_pdf  # noqa: E402

FIXTURES_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "fixtures", "case6")
)
FIXTURES_MISSING = not os.path.isfile(os.path.join(FIXTURES_DIR, "known_issues.json"))
pytestmark = pytest.mark.skipif(
    FIXTURES_MISSING,
    reason="Case 6 fixtures chua duoc sinh - chay scripts/quality_fixtures/generate_case6_fixtures.py truoc",
)


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _ground_truth(rel_path: str) -> str:
    with open(os.path.join(FIXTURES_DIR, rel_path), encoding="utf-8") as f:
        return f.read()


def test_multi_column_pdf_extracted_in_correct_reading_order():
    docs = load_pdf(os.path.join(FIXTURES_DIR, "multi_column.pdf"))
    assert len(docs) == 1
    assert docs[0].metadata["extraction_method"] == "multi_column_reordered"

    score = _similarity(docs[0].page_content, _ground_truth("ground_truth/multi_column.txt"))
    assert score > 0.9, f"similarity={score:.3f} qua thap, chua khoi phuc dung thu tu doc"


def test_scanned_pdf_falls_back_to_ocr():
    docs = load_pdf(os.path.join(FIXTURES_DIR, "scanned_image.pdf"))
    assert len(docs) == 1
    assert docs[0].metadata["extraction_method"] == "ocr"

    score = _similarity(docs[0].page_content, _ground_truth("ground_truth/scanned_image.txt"))
    assert score > 0.9, f"similarity={score:.3f} qua thap, OCR fallback khong hoat dong tot"


def test_single_column_pdf_not_misflagged_as_multi_column(tmp_path):
    reportlab_canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    from reportlab.lib.pagesizes import A4

    pdf_path = str(tmp_path / "single_column.pdf")
    lines = [
        "CHINH SACH NGHI PHEP",
        "",
        "Nhan vien duoc nghi phep 12 ngay moi nam, tinh tu ngay ky",
        "hop dong chinh thuc. So ngay phep duoc cong don theo thang.",
    ]
    c = reportlab_canvas.Canvas(pdf_path, pagesize=A4)
    c.setFont("Helvetica", 11)
    y = 780
    for line in lines:
        c.drawString(72, y, line)
        y -= 18
    c.showPage()
    c.save()

    docs = load_pdf(pdf_path)
    assert docs[0].metadata["extraction_method"] == "native"
    assert "Nhan vien duoc nghi phep 12 ngay moi nam" in docs[0].page_content


def test_known_issues_oracle_matches_fixture_files():
    with open(os.path.join(FIXTURES_DIR, "known_issues.json"), encoding="utf-8") as f:
        known_issues = json.load(f)
    for entry in known_issues["files"]:
        assert os.path.isfile(os.path.join(FIXTURES_DIR, entry["path"])), entry["path"]
