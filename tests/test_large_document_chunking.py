"""
Case 4 (volume lon / chunk size) - kiem tra chunking co giu nguyen fact khi
tai lieu dai (8-10+ trang) hay khong. Dung fixture that
tests/fixtures/case04_large_doc/ (tai lieu ~4400 tu, render thu
o dinh dang 12pt/le 2.54cm/giãn dong 1.15 ra dung 10 trang) + gold_set.json
(18 fact rai deu dau/giua/cuoi tai lieu).

Pham vi test nay: CHI kiem tra o muc chunking (RecursiveCharacterTextSplitter
that, khong can embedding/model that) - tuc la "sau khi cat chunk, moi fact
co con nam tron trong it nhat 1 chunk hay bi cat doi giua ranh gioi khong".
Day la dieu kien CAN nhung CHUA DU de dam bao retrieval that dung - retrieval
that (Recall@k voi BGE-m3 that) can chay tren may nguoi dung, xem
docs/engineering/reports/case-studies/case-04-volume-lon.md.
"""
import json
import os

import pytest
from langchain_core.documents import Document

from app.ingest import split_documents

FIXTURE_DIR = os.path.join(
    os.path.dirname(__file__), "fixtures", "case04_large_doc"
)
DOC_PATH = os.path.join(FIXTURE_DIR, "so-tay-nhan-vien-tong-hop.md")
GOLD_SET_PATH = os.path.join(FIXTURE_DIR, "gold_set.json")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(DOC_PATH) or not os.path.isfile(GOLD_SET_PATH),
    reason="Case 4 large-doc fixture missing",
)


def _load_gold_set():
    with open(GOLD_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def _load_doc_text():
    with open(DOC_PATH, encoding="utf-8") as f:
        return f.read()


def _split_at(text, chunk_size, chunk_overlap):
    doc = Document(page_content=text, metadata={"source": "so-tay-nhan-vien-tong-hop.md"})
    return split_documents([doc], chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _fact_survives(chunks, keywords):
    return any(all(kw in chunk.page_content for kw in keywords) for chunk in chunks)


def test_fixture_document_is_at_least_8_to_10_pages_worth_of_content():
    """Guard chong tai lieu bi rut gon vo tinh - nguong 4000 tu tuong duong
    ~8 trang o muc uoc luong bao thu nhat (600 tu/trang, dac hon thuc te)."""
    word_count = len(_load_doc_text().split())
    assert word_count >= 4000


def test_every_gold_fact_exists_verbatim_in_source_document():
    """Sanity check tren chinh tai lieu goc (chua chunk) - tranh gold_set
    'ao' neu tai lieu bi sua sau nay ma khong cap nhat gold_set theo."""
    text = _load_doc_text()
    gold = _load_gold_set()
    for item in gold["gold_set"]:
        for keyword in item["expected_answer_contains"]:
            assert keyword in text, f"{item['id']}: '{keyword}' khong con trong tai lieu goc"


def test_every_gold_fact_survives_intact_at_production_chunk_size():
    """Cau hoi chinh: voi chunk_size/overlap giong production
    (app/ingest.py::split_documents mac dinh 800/100), moi fact co con
    nguyen ven trong IT NHAT 1 chunk hay bi cat doi giua ranh gioi khien
    khong chunk nao chua du thong tin de tra loi dung."""
    chunks = _split_at(_load_doc_text(), chunk_size=800, chunk_overlap=100)
    gold = _load_gold_set()

    failures = [
        item["id"] for item in gold["gold_set"]
        if not _fact_survives(chunks, item["expected_answer_contains"])
    ]
    assert failures == [], f"Cac fact bi cat doi giua ranh gioi chunk: {failures}"


def test_gold_facts_survive_regardless_of_position_in_document():
    """Kiem tra rieng tung nhom vi tri (beginning/early_middle/middle/
    late_middle/end) deu 'song sot' 100% sau chunking - phong ngua truong
    hop chi fact o dau tai lieu moi an toan con fact cang ve cuoi cang de
    bi vo tinh cat doi (vd do do dai/cau truc doan van khac nhau giua cac
    phan)."""
    chunks = _split_at(_load_doc_text(), chunk_size=800, chunk_overlap=100)
    gold = _load_gold_set()

    by_position: dict[str, list[bool]] = {}
    for item in gold["gold_set"]:
        survived = _fact_survives(chunks, item["expected_answer_contains"])
        by_position.setdefault(item["position_in_doc"], []).append(survived)

    assert set(by_position.keys()) >= {"beginning", "middle", "end"}
    for position, results in by_position.items():
        assert all(results), f"Vi tri '{position}' co fact bi mat sau khi chunking"


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(300, 30), (800, 100), (1600, 150)])
def test_chunk_size_comparison_survival_rate(chunk_size, chunk_overlap):
    """Khong ky vong ty le giong nhau o moi chunk_size - muc dich la QUAN
    SAT ty le fact con nguyen ven o tung muc, lam du lieu thuc te cho quyet
    dinh chunk size (xem refinement case 04: 'chon chunk size bang eval,
    khong doan'). Rieng chunk_size=800/overlap=100 (dang dung trong
    production) la nguong THAT SU duoc assert phai dat 100%."""
    chunks = _split_at(_load_doc_text(), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    gold = _load_gold_set()

    survived = sum(
        1 for item in gold["gold_set"] if _fact_survives(chunks, item["expected_answer_contains"])
    )
    total = len(gold["gold_set"])
    print(
        f"\nchunk_size={chunk_size} overlap={chunk_overlap}: "
        f"{survived}/{total} fact con nguyen ven ({survived / total:.0%}), "
        f"so chunk sinh ra = {len(chunks)}"
    )

    if (chunk_size, chunk_overlap) == (800, 100):
        assert survived == total
