"""
Case 3: kiem tra check_department_mismatch/find_department_mismatches/
append_department_flags. Dung doan text tong hop tu chinh tu khoa da
verify trong app/dept_classifier.py (khong doan chu moi), dam bao test
phan anh dung logic classifier that.
"""
import json
import os

from app.dir_mismatch import (
    append_department_flags,
    check_department_mismatch,
    find_department_mismatches,
)

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "case03_dir_mismatch"
)

_LEGAL_LIKE_TEXT = (
    "Quốc hội thông qua ngày 20/11/2019. Trong Bộ luật này, người lao động là "
    "người làm việc cho người sử dụng lao động là tổ chức có thuê mướn. "
    "Phạm vi điều chỉnh và đối tượng áp dụng được giải thích từ ngữ ở Điều 3."
)
_HR_LIKE_TEXT = (
    "Checklist onboarding cho nhân viên mới: phòng nhân sự chào mừng, phân công "
    "buddy hòa nhập, quản lý trực tiếp theo dõi check-in 30-60-90 ngày. Áp dụng "
    "phụ cấp thâm niên và thưởng chuyên cần trên phiếu lương."
)
_NO_SIGNAL_TEXT = "Hôm nay trời đẹp, không có nội dung liên quan phòng ban nào."


def test_content_matching_path_department_is_not_flagged():
    assert check_department_mismatch("hr/checklist.md", _HR_LIKE_TEXT) is None


def test_content_from_different_department_than_path_is_flagged():
    flag = check_department_mismatch("hr/nham-lan.md", _LEGAL_LIKE_TEXT)

    assert flag is not None
    assert flag["path"] == "hr/nham-lan.md"
    assert flag["path_department"] == "hr"
    assert flag["content_department"] == "legal"


def test_no_signal_content_is_not_flagged():
    """Thieu tin hieu (khong co tu khoa nao match) khac voi co tin hieu trai
    nguoc - KHONG nen flag khi khong du du lieu de ket luan, tranh false
    positive tren file ngan/chua ro chu de."""
    assert check_department_mismatch("hr/rong.md", _NO_SIGNAL_TEXT) is None


def test_path_outside_known_departments_is_ignored():
    """File khong nam trong 1 trong 4 thu muc department da biet (vd file o
    root, hoac thu muc scratch/tmp) - khong co "path department" hop le de
    so sanh, bo qua khong xet."""
    assert check_department_mismatch("README.md", _LEGAL_LIKE_TEXT) is None
    assert check_department_mismatch("misc/note.md", _LEGAL_LIKE_TEXT) is None


def test_find_department_mismatches_scans_multiple_files():
    documents = {
        "hr/checklist.md": _HR_LIKE_TEXT,
        "hr/nham-lan.md": _LEGAL_LIKE_TEXT,
        "legal/bo-luat.md": _LEGAL_LIKE_TEXT,
    }
    flags = find_department_mismatches(documents)

    assert len(flags) == 1
    assert flags[0]["path"] == "hr/nham-lan.md"


def test_append_department_flags_deduplicates_by_path_and_hash(tmp_path):
    flag_path = str(tmp_path / "dept_flags.json")
    flag = check_department_mismatch("hr/nham-lan.md", _LEGAL_LIKE_TEXT)

    added_first = append_department_flags([flag], flag_path)
    added_second = append_department_flags([flag], flag_path)  # chay lai, khong doi

    assert added_first == 1
    assert added_second == 0


def test_append_department_flags_reflags_when_content_hash_changes(tmp_path):
    """Neu noi dung file doi (hash doi) sau khi da flag lan truoc, phai flag
    lai tu dau - KHONG tu ke thua quyet dinh cu (dung nguyen tac da chot o
    refinement case 03)."""
    flag_path = str(tmp_path / "dept_flags.json")
    flag_v1 = check_department_mismatch("hr/nham-lan.md", _LEGAL_LIKE_TEXT)
    append_department_flags([flag_v1], flag_path)

    changed_text = _LEGAL_LIKE_TEXT + " Nghị quyết bổ sung thêm nội dung mới."
    flag_v2 = check_department_mismatch("hr/nham-lan.md", changed_text)
    added = append_department_flags([flag_v2], flag_path)

    assert flag_v1["content_hash"] != flag_v2["content_hash"]
    assert added == 1


def test_known_issues_oracle_matches_fixture_files():
    """Chay lai tren fixture that (tests/fixtures/case03_dir_mismatch/)
    khop dung voi known_issues.json - dam bao ca file loi lan file dung deu
    duoc xu ly dung nhu ky vong, khong chi test tren doan text tong hop."""
    known_issues_path = os.path.join(FIXTURE_DIR, "known_issues.json")
    with open(known_issues_path, encoding="utf-8") as f:
        known_issues = json.load(f)

    documents = {}
    for dirpath, _, filenames in os.walk(FIXTURE_DIR):
        for filename in filenames:
            if not filename.endswith(".md"):
                continue
            path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(path, FIXTURE_DIR).replace(os.sep, "/")
            with open(path, encoding="utf-8") as doc_file:
                documents[rel_path] = doc_file.read()

    flags = find_department_mismatches(documents)
    flagged_paths = {f["path"] for f in flags}

    for entry in known_issues["files"]:
        if entry["issue_type"] == "department_mismatch":
            assert entry["path"] in flagged_paths, f"{entry['path']} phai bi flag nhung khong"
            matching = next(f for f in flags if f["path"] == entry["path"])
            assert matching["content_department"] == entry["expected_content_department"]
        else:
            assert entry["path"] not in flagged_paths, f"{entry['path']} khong duoc flag nhung bi flag"
