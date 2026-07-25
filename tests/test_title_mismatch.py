"""
Case 10: kiem tra check_title_content_mismatch/find_title_content_mismatches/
append_title_mismatch_flags. Bao gom kiem chung tren CHINH corpus that
(data/raw/, phai 0 false positive) truoc khi tin tuong dung lam co che flag.
"""
import json
import os

from app.title_mismatch import (
    append_title_mismatch_flags,
    check_title_content_mismatch,
    extract_title,
    find_title_content_mismatches,
)

DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "case10_title_mismatch"
)

# CHI 4 thu muc case-study goc - xem giai thich chi tiet trong
# tests/test_dept_classifier.py::DEPARTMENT_DIRS (cung ly do: data/raw/
# gio co them legal_real/ va wiki/ khong thuoc pham vi "0 false positive"
# ma test nay xac lap tu dau, chua tung duoc tune/verify tren du lieu do).
DEPARTMENT_DIRS = ["hr", "finance", "legal", "engineering"]


def test_extract_title_finds_first_h1():
    assert extract_title("# Chính sách nghỉ phép\n\nNội dung.") == "Chính sách nghỉ phép"


def test_extract_title_returns_none_without_h1():
    assert extract_title("## Chỉ có H2\n\nKhông có H1.") is None


def test_real_corpus_files_are_never_flagged():
    """0 false positive tren 6 file that dang dung trong data/raw - dieu
    kien bat buoc truoc khi tin tuong co che nay (giong yeu cau da ap dung
    cho dept_classifier o Case 3)."""
    flagged = []
    for dept in DEPARTMENT_DIRS:
        dept_dir = os.path.join(DATA_RAW, dept)
        if not os.path.isdir(dept_dir):
            continue
        for dirpath, _, filenames in os.walk(dept_dir):
            for filename in filenames:
                if not filename.endswith(".md"):
                    continue
                path = os.path.join(dirpath, filename)
                text = open(path, encoding="utf-8").read()
                flag = check_title_content_mismatch(filename, text)
                if flag:
                    flagged.append((filename, flag))

    assert flagged == [], f"False positive tren du lieu that: {flagged}"


def test_title_matching_body_is_not_flagged():
    text = "# Chính sách nghỉ phép\n\nNhân viên được nghỉ phép năm 12 ngày mỗi năm."
    assert check_title_content_mismatch("x.md", text) is None


def test_title_swapped_with_unrelated_body_is_flagged():
    text = (
        "# Chính sách nghỉ phép năm\n\n"
        "Code review là bắt buộc đối với mọi merge request. Reviewer và maintainer "
        "phụ trách backend, frontend theo quy trình SLO đã thống nhất."
    )
    flag = check_title_content_mismatch("x.md", text)
    assert flag is not None
    assert flag["overlap_ratio"] < 0.34


def test_title_with_too_few_keywords_is_not_flagged():
    """Tieu de qua ngan/chung chung (vd chi 1 tu khoa co nghia) khong du de
    ket luan - tranh false positive tren tieu de mo ho."""
    text = "# FAQ\n\nNội dung bất kỳ không liên quan gì tới chữ FAQ."
    assert check_title_content_mismatch("x.md", text) is None


def test_append_title_mismatch_flags_deduplicates_across_runs(tmp_path):
    flag_path = str(tmp_path / "title_flags.json")
    text = (
        "# Chính sách nghỉ phép năm\n\nCode review reviewer maintainer backend "
        "frontend merge request SLO."
    )
    flag = check_title_content_mismatch("x.md", text)

    added_first = append_title_mismatch_flags([flag], flag_path)
    added_second = append_title_mismatch_flags([flag], flag_path)

    assert added_first == 1
    assert added_second == 0


def test_known_issues_oracle_matches_fixture_files():
    with open(os.path.join(FIXTURE_DIR, "known_issues.json"), encoding="utf-8") as f:
        known_issues = json.load(f)

    documents = {}
    for filename in os.listdir(FIXTURE_DIR):
        if not filename.endswith(".md"):
            continue
        with open(os.path.join(FIXTURE_DIR, filename), encoding="utf-8") as doc_file:
            documents[filename] = doc_file.read()

    flags = find_title_content_mismatches(documents)
    flagged_paths = {f["path"] for f in flags}

    for entry in known_issues["files"]:
        if entry["issue_type"] == "title_content_mismatch":
            assert entry["path"] in flagged_paths
        else:
            assert entry["path"] not in flagged_paths
