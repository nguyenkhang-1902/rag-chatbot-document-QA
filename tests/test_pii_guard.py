"""
Kiem tra check_pii/find_pii_flags/append_pii_flags. Bao gom kiem chung
tren CHINH corpus that (data/raw/, phai 0 false positive) truoc khi tin
tuong dung lam co che flag - cung nguyen tac da ap dung cho
dept_classifier.py (case 03) va title_mismatch.py (case 10)."""
import os

from app.pii_guard import _mask, append_pii_flags, check_pii, find_pii_flags

DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
DEPARTMENT_DIRS = ["hr", "finance", "legal", "engineering"]


def test_clean_text_is_not_flagged():
    text = "Chính sách nghỉ phép năm quy định nhân viên được nghỉ 12 ngày."
    assert check_pii("x.md", text) is None


def test_detects_email():
    text = "Liên hệ hỗ trợ qua email nguyenvana@congty.com để được giải đáp."
    flag = check_pii("x.md", text)
    assert flag is not None
    assert any(m["type"] == "email" for m in flag["matches"])


def test_detects_vietnamese_phone_number():
    text = "Số điện thoại hỗ trợ khách hàng: 0912345678, gọi trong giờ hành chính."
    flag = check_pii("x.md", text)
    assert flag is not None
    assert any(m["type"] == "phone" for m in flag["matches"])


def test_detects_id_number_only_with_context_keyword():
    text = "Nhân viên xuất trình CCCD số 001234567890 khi làm thủ tục."
    flag = check_pii("x.md", text)
    assert flag is not None
    assert any(m["type"] == "id_number" for m in flag["matches"])


def test_bare_digit_sequence_without_context_is_not_flagged():
    """Chuoi so dai (vd so dieu luat, ma van ban) rat pho bien trong van
    ban that - KHONG duoc flag nham neu khong co tu khoa ngu canh ro rang
    (CCCD/CMND/can cuoc/chung minh) di kem, tranh false positive tran lan."""
    text = "Nghị định số 123456789012 quy định chi tiết thi hành một số điều."
    flag = check_pii("x.md", text)
    assert flag is None


def test_mask_redacts_middle_keeps_first_and_last_two_chars():
    assert _mask("0912345678") == "09******78"
    assert _mask("ab") == "**"


def test_matches_store_masked_value_not_raw():
    text = "Email liên hệ: khang.nguyen@example.com"
    flag = check_pii("x.md", text)
    masked = flag["matches"][0]["masked_value"]
    assert "khang.nguyen@example.com" not in masked
    assert "*" in masked


def test_find_pii_flags_scans_multiple_documents():
    documents = {
        "a.md": "Nội dung bình thường không có gì nhạy cảm.",
        "b.md": "Liên hệ: support@company.vn hoặc gọi 0987654321.",
    }
    flags = find_pii_flags(documents)
    assert len(flags) == 1
    assert flags[0]["path"] == "b.md"


def test_append_pii_flags_deduplicates_across_runs(tmp_path):
    flag_path = str(tmp_path / "pii_flags.json")
    flag = check_pii("x.md", "Email: a@b.com")

    added_first = append_pii_flags([flag], flag_path)
    added_second = append_pii_flags([flag], flag_path)

    assert added_first == 1
    assert added_second == 0


def test_real_corpus_files_are_never_flagged():
    """0 false positive tren corpus that dang dung trong data/raw - dieu
    kien bat buoc truoc khi tin tuong co che nay (giong yeu cau da ap dung
    cho dept_classifier o Case 3 va title_mismatch o Case 10)."""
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
                flag = check_pii(filename, text)
                if flag:
                    flagged.append((filename, flag))

    assert flagged == [], f"False positive tren du lieu that: {flagged}"
