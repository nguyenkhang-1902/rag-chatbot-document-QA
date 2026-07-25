"""Case 1: kiem tra normalize_whitespace/detect_boilerplate_lines/
strip_boilerplate/clean_corpus. Bao gom kiem chung tren corpus that
(data/raw/) de dam bao khong co false positive (vd dong cu phap markdown
nhu '|---|---|' - loi da gap va sua trong qua trinh tune)."""
import os

from app.text_cleaner import (
    clean_corpus,
    detect_boilerplate_lines,
    normalize_whitespace,
    strip_boilerplate,
)

DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def test_normalize_whitespace_collapses_excess_blank_lines():
    text = "Dòng 1\n\n\n\n\nDòng 2"
    assert normalize_whitespace(text) == "Dòng 1\n\nDòng 2"


def test_normalize_whitespace_strips_trailing_spaces_and_crlf():
    text = "Dòng có khoảng trắng cuối   \r\nDòng 2\r\n"
    result = normalize_whitespace(text)
    assert "\r" not in result
    assert "   \n" not in result


def test_detect_boilerplate_lines_finds_lines_repeated_across_many_files():
    docs = {
        f"file{i}.md": f"Nội dung riêng file {i}.\n© 2026 Công ty ABC. Mọi quyền được bảo lưu.\nThêm nội dung."
        for i in range(4)
    }
    boilerplate = detect_boilerplate_lines(docs)
    assert "© 2026 Công ty ABC. Mọi quyền được bảo lưu." in boilerplate


def test_detect_boilerplate_ignores_markdown_table_syntax_lines():
    """Dong cu phap markdown (vd hang phan cach bang '|---|---|') lap lai o
    nhieu file la BINH THUONG (cau truc dinh dang hop le), KHONG phai rac -
    day la false positive that su gap phai khi tune tren corpus that."""
    docs = {
        f"file{i}.md": "| A | B |\n|---|---|\n| 1 | 2 |" for i in range(4)
    }
    boilerplate = detect_boilerplate_lines(docs)
    assert "|---|---|" not in boilerplate


def test_detect_boilerplate_requires_minimum_document_count():
    """Corpus qua nho (duoi min_doc_count) khong nen chay boilerplate
    detection - de tranh flag nham tren corpus it file."""
    docs = {"a.md": "Dòng chung giống hệt nhau ở 2 file.", "b.md": "Dòng chung giống hệt nhau ở 2 file."}
    assert detect_boilerplate_lines(docs, min_doc_count=3) == set()


def test_strip_boilerplate_removes_matching_lines_only():
    text = "Giữ dòng này.\nXoá dòng này.\nGiữ dòng khác."
    result = strip_boilerplate(text, {"Xoá dòng này."})
    assert "Xoá dòng này." not in result
    assert "Giữ dòng này." in result
    assert "Giữ dòng khác." in result


def test_clean_corpus_end_to_end():
    docs = {
        f"file{i}.md": f"Nội dung {i}.\n\n\n© Bản quyền công ty XYZ giữ lại toàn bộ.\nThêm dòng."
        for i in range(4)
    }
    cleaned = clean_corpus(docs)
    for source, text in cleaned.items():
        assert "© Bản quyền công ty XYZ giữ lại toàn bộ." not in text
        assert "\n\n\n" not in text


def test_real_corpus_has_no_false_positive_boilerplate():
    """0 boilerplate gia tren 6 file that dang dung - dieu kien bat buoc
    truoc khi wire vao ingest() mac dinh (giong yeu cau da ap dung cho
    dept_classifier o Case 3, title_mismatch o Case 10)."""
    docs = {}
    for dirpath, _, filenames in os.walk(DATA_RAW):
        for filename in filenames:
            if filename.endswith(".md"):
                path = os.path.join(dirpath, filename)
                docs[filename] = open(path, encoding="utf-8").read()

    boilerplate = detect_boilerplate_lines(docs)
    assert boilerplate == set(), f"False positive boilerplate tren du lieu that: {boilerplate}"
