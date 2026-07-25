"""
Case 3: kiem tra do chinh xac cua classifier tren CHINH corpus that dang
dung trong project (data/raw/) - dieu kien BAT BUOC truoc khi tin tuong
dung classifier nay lam co che flag mismatch, tranh flag sai tren du lieu
that dang dat dung cho.
"""
import os

from app.dept_classifier import predicted_department

DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# CHI 4 thu muc case-study goc (hr/finance/legal/engineering) - KHONG quet
# toan bo data/raw/ bang os.walk nua. Phat hien 2026-07-24: sau khi them
# data/raw/legal_real/ (500+ van ban luat that tu Zalo Legal Text Retrieval,
# xem case-12) va data/raw/wiki/ (Wikipedia, xem case-00), os.walk(DATA_RAW)
# quet luon 2 thu muc nay - classifier chi biet doan 4 nhan hr/finance/
# legal/engineering nen MOI file trong legal_real/wiki deu bi tinh la "doan
# sai" (vi "expected" suy tu ten thu muc cha la "legal_real"/"wiki", khong
# phai nhan classifier co the tra ve) - day la loi gia dinh cua TEST (test
# tuong "data/raw" chi co 4 thu muc case-study), khong phai loi that cua
# classifier. Sua bang cach gioi han ro DEPARTMENT_DIRS thay vi quet mu.
DEPARTMENT_DIRS = ["hr", "finance", "legal", "engineering"]


def _real_corpus_files():
    files = []
    for dept in DEPARTMENT_DIRS:
        dept_dir = os.path.join(DATA_RAW, dept)
        if not os.path.isdir(dept_dir):
            continue
        for dirpath, _, filenames in os.walk(dept_dir):
            for filename in sorted(filenames):
                if filename.endswith(".md"):
                    files.append(os.path.join(dirpath, filename))
    return files


def test_classifier_predicts_correct_department_for_every_real_file():
    """6/6 file that trong data/raw phai duoc doan dung department tu noi
    dung - day la nguong toi thieu de tin tuong dung classifier lam co che
    flag (neu sai tren chinh du lieu dung, se flag nham hang loat)."""
    files = _real_corpus_files()
    assert len(files) >= 5, "Corpus that qua it file de kiem chung classifier"

    wrong = []
    for path in files:
        expected = os.path.basename(os.path.dirname(path))
        text = open(path, encoding="utf-8").read()
        predicted, scores = predicted_department(text)
        if predicted != expected:
            wrong.append((os.path.basename(path), expected, predicted, scores))

    assert wrong == [], f"Classifier doan sai tren du lieu that: {wrong}"


def test_classifier_returns_none_when_no_keyword_signal():
    predicted, scores = predicted_department("Xin chào, hôm nay trời đẹp.")
    assert predicted is None


def test_classifier_returns_none_on_tie_between_departments():
    """1 diem hoa cho hr va 1 diem hoa cho finance -> hoa, khong du ro rang
    de ket luan mot ben cu the."""
    text = "onboarding và tạm ứng"  # 1 tu khoa hr, 1 tu khoa finance
    predicted, scores = predicted_department(text)
    assert scores["hr"] == scores["finance"] == 1
    assert predicted is None
