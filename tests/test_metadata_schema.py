"""Case 2 (schema metadata bat buoc) + Case 5 (tach department/subpath khi
thu muc long sau)."""
from app.metadata_schema import (
    REQUIRED_METADATA_FIELDS,
    build_metadata,
    split_department_and_subpath,
    validate_metadata,
)


def test_split_department_and_subpath_one_level():
    dept, subpath = split_department_and_subpath("hr/chinh-sach-luong.md")
    assert dept == "hr"
    assert subpath == "chinh-sach-luong.md"


def test_split_department_and_subpath_nested_multiple_levels():
    """Case 5: thu muc long sau (hr/policies/2026/) khong lam vo viec tach
    department - chi lay dung segment dau, phan con lai gop nguyen vao
    subpath du long bao nhieu cap."""
    dept, subpath = split_department_and_subpath("hr/policies/2026/chinh-sach.md")
    assert dept == "hr"
    assert subpath == "policies/2026/chinh-sach.md"


def test_split_department_and_subpath_file_at_root():
    dept, subpath = split_department_and_subpath("README.md")
    assert dept is None
    assert subpath == "README.md"


def test_build_metadata_has_all_required_fields(tmp_path):
    file_path = tmp_path / "a.md"
    file_path.write_text("nội dung", encoding="utf-8")

    metadata = build_metadata("hr/a.md", str(file_path))

    assert set(REQUIRED_METADATA_FIELDS) <= set(metadata.keys())
    assert metadata["source"] == "hr/a.md"
    assert metadata["department"] == "hr"
    assert metadata["subpath"] == "a.md"
    assert metadata["updated_at"]  # non-empty ISO string
    assert metadata["ingested_at"]


def test_validate_metadata_passes_for_well_formed_metadata(tmp_path):
    file_path = tmp_path / "a.md"
    file_path.write_text("x", encoding="utf-8")
    metadata = build_metadata("hr/a.md", str(file_path))

    assert validate_metadata(metadata) == []


def test_validate_metadata_allows_none_department_for_root_file(tmp_path):
    file_path = tmp_path / "a.md"
    file_path.write_text("x", encoding="utf-8")
    metadata = build_metadata("a.md", str(file_path))

    assert metadata["department"] is None
    assert validate_metadata(metadata) == []  # department=None la hop le


def test_validate_metadata_flags_missing_fields():
    """Thieu HAN key (khong phai chi gia tri None) la loi schema that su -
    ke ca voi "department" (department chi duoc phep la None neu key CO
    mat va gia tri la None, khong phai khi thieu han key)."""
    incomplete = {"source": "a.md"}
    missing = validate_metadata(incomplete)

    assert set(missing) == {"department", "subpath", "updated_at", "ingested_at"}


def test_validate_metadata_allows_department_key_present_with_none_value():
    complete_with_none_dept = {
        "source": "a.md",
        "department": None,
        "subpath": "a.md",
        "updated_at": "2026-07-23T00:00:00+00:00",
        "ingested_at": "2026-07-23T00:00:00+00:00",
    }
    assert validate_metadata(complete_with_none_dept) == []
