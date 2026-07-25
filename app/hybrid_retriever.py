"""
Hybrid search: ket hop BM25 (sparse, tu khoa) + dense retrieval (Chroma,
embedding) qua Reciprocal Rank Fusion (RRF).

VI SAO CAN HYBRID (khong chi dense-only nhu app/chain.py hien tai): dense
retrieval (embedding) manh ve dong nghia/lien quan ngu nghia nhung YEU voi
tu khoa hiem gan nhu tuyet doi (ma dieu luat "Dieu 15", ten rieng, ma so
hoa don) - nhung tu nay thuong khong co du tin hieu trong khong gian
embedding (dac biet embedding da ngon ngu, khong chuyen sau tieng Viet
hanh chinh/phap ly). BM25 (dem tu khoa, TF-IDF-based) nguoc lai: manh voi
tu khoa hiem, YEU voi dong nghia/dien dat khac. Ket hop ca 2 bu duoc diem
yeu cho nhau - day la ly do pho bien nhat trong nganh de dung hybrid thay
vi 1 trong 2 rieng le, khong phai dac thu project nay.

VI SAO RRF (rank-based) THAY VI cong diem truc tiep (weighted score sum):
BM25 score KHONG bi chan tren (co the la 0..20+ tuy do dai tai lieu/query)
con cosine similarity nam trong [-1, 1] - cong truc tiep 2 thang do khac
nhau can chuan hoa (min-max hay z-score) va tune trong so alpha, de vo khi
phan phoi diem doi (vd corpus doi). RRF chi dung THU HANG (rank), khong
dung diem tho, nen on dinh hon, khong can tune - ky thuat chuan (Cormack et
al. 2009), khong tu sang che rieng cho project nay.

YEU CAU: moi chunk trong store phai co metadata "content_hash" (co san tu
app/dedup.py::content_hash, duoc gan khi ingest) - dung lam id on dinh de
gop hang giua BM25 (index rieng, tokenize lai) va Chroma (dense, id noi
bo rieng) - 2 he thong nay khong chia se 1 dinh dang id chung.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

RRF_K = 60  # hang so RRF chuan trong literature - khong tune rieng
DEFAULT_FETCH_K = 20  # so ung vien lay tu MOI nhanh (sparse/dense) truoc khi fuse

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _strip_diacritics(text: str) -> str:
    """Bo dau tieng Viet (a1 -> a, thi -> thi...). "d"/"D" xu ly rieng vi
    NFD KHONG tach duoc no (dd la 1 ky tu goc rieng, U+0111, khong phai
    "d" + dau ket hop) - phai .replace() truoc khi NFD strip cac dau con
    lai (sac/huyen/hoi/nga/nang, mu/trang tren nguyen am).

    LY DO CAN HAM NAY (phat hien thuc te, khong phai phong thu ly thuyet):
    do BM25 tren 1 gold set that (case-04, 18 cau hoi) cho Recall@4 =
    61.1% - thap bat thuong. Truy ra nguyen nhan: cau hoi trong gold_set.json
    duoc go KHONG dau ("Thoi gian lam them gio...") trong khi tai lieu goc
    co dau day du ("Thời gian làm thêm giờ...") - token hoa tach dau se ra
    2 chuoi ky tu HOAN TOAN KHAC NHAU du cung 1 tu, khien BM25 (khop tu
    khoa CHINH XAC) gan nhu khong tim duoc gi. Chuan hoa bo dau CA 2 PHIA
    (corpus luc index + query luc tim) truoc khi tokenize da dua Recall@4
    tu 61.1% len 100% tren chinh gold set do (xac minh thuc te, khong suy
    doan) - xem docs/engineering/reports/case-studies/
    retrieval-serving-optimization-report.md.

    Day KHONG chi la fix cho 1 fixture loi: nguoi dung tieng Viet THAT
    cung thuong go khong dau (dien thoai/ban phim khong ho tro dau, go
    nhanh...) - chuan hoa bo dau giup BM25 khong bi vo hoan toan trong tinh
    huong nay, du co the tang nhe false-positive (vd "ma"/"mà"/"má" gop
    lam 1 token) - danh doi chap nhan duoc vi day chi la 1 nhanh trong
    hybrid (RRF), nhanh dense + reranker (neu bat) van phan biet duoc ngu
    nghia dua tren embedding/cross-encoder, khong chi dua vao BM25."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    """Tokenize: bo dau tieng Viet (xem _strip_diacritics) + lowercase +
    tach theo tu (\\w+, Unicode-aware). Rule-based, khong can model rieng cho
    tokenization - dong nhat nguyen tac "rule-based truoc, model sau" da
    dung xuyen suot cac case study truoc (vd dept_classifier.py)."""
    return _TOKEN_RE.findall(_strip_diacritics(text.lower()))


@dataclass
class BM25Corpus:
    """Snapshot BM25 index tren toan bo chunk co trong store TAI THOI DIEM
    build. KHONG tu dong cap nhat khi store doi (them/xoa chunk) - phai goi
    lai build_bm25_corpus() sau moi lan ingest, giong cach dense index cua
    Chroma cung can add_documents() moi lan, khong tu dong bo."""

    ids: list[str]
    documents: list[Document]
    bm25: BM25Okapi | None


def build_bm25_corpus(store) -> BM25Corpus:
    """Keo toan bo chunk tu Chroma (page_content + metadata) de build BM25
    index tren tat ca. Dung metadata["content_hash"] (co san tu ingest,
    xem app/dedup.py) lam id on dinh - KHONG tu tinh hash rieng o day de
    tranh 2 noi dinh nghia hash khac nhau."""
    raw = store.get(include=["documents", "metadatas"])
    ids: list[str] = []
    documents: list[Document] = []
    corpus_tokens: list[list[str]] = []

    for text, meta in zip(raw["documents"], raw["metadatas"]):
        meta = meta or {}
        h = meta.get("content_hash")
        if not h:
            continue  # chunk khong co content_hash (hiem - vd ingest tu ban cu truoc khi co Case 8) - bo qua khoi BM25, khong crash
        ids.append(h)
        documents.append(Document(page_content=text, metadata=meta))
        corpus_tokens.append(tokenize(text))

    bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
    return BM25Corpus(ids=ids, documents=documents, bm25=bm25)


def bm25_search(corpus: BM25Corpus, query: str, k: int) -> list[tuple[str, Document]]:
    """Top-k (content_hash, Document) theo BM25 score giam dan. Loai diem 0
    (khong khop tu khoa nao) - tranh RRF cong diem cho ket qua khong lien
    quan chi vi no lot vao top-k theo thu tu index."""
    if corpus.bm25 is None or not corpus.ids:
        return []
    scores = corpus.bm25.get_scores(tokenize(query))
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(corpus.ids[i], corpus.documents[i]) for i in ranked_idx if scores[i] > 0]


def dense_search(store, query: str, k: int) -> list[tuple[str, Document]]:
    """Top-k (content_hash, Document) tu Chroma dense search. Chunk khong
    co content_hash (hiem) bi bo qua khoi RRF, khong lam crash."""
    docs = store.similarity_search(query, k=k)
    out = []
    for doc in docs:
        h = doc.metadata.get("content_hash")
        if h:
            out.append((h, doc))
    return out


def dense_search_with_scores(store, query: str, k: int) -> list[tuple[str, Document, float]]:
    """Giong dense_search() nhung GIU LAI diem confidence [0,1] (cao hon =
    giong hon, qua similarity_search_with_relevance_scores()) - dung RIENG
    cho co che gate reranker (app/chain.py, xem settings.reranker_gate_
    threshold). dense_search() goc KHONG doi/khong dung ham nay - RRF chi
    dung THU HANG, co y khong dua diem tho vao fusion (xem docstring dau
    file), nen 2 duong nay tach biet co chu dich, khong phai trung lap.

    Tra ve [] neu store khong ho tro similarity_search_with_relevance_scores
    (vd test double don gian) thay vi crash - phia goi (chain.py) phai tu
    fallback ve hanh vi "luon rerank" khi khong lay duoc diem."""
    try:
        pairs = store.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        return []
    out = []
    for doc, score in pairs:
        h = doc.metadata.get("content_hash")
        if h:
            out.append((h, doc, score))
    return out


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, Document]]], rrf_k: int = RRF_K
) -> list[tuple[str, Document, float]]:
    """RRF chuan: score(d) = sum qua moi danh sach cua 1/(rrf_k + rank),
    rank bat dau tu 1 (khong phai 0). Doc chi xuat hien o 1 trong 2 danh
    sach van duoc tinh diem (khong bi loai) - dung diem tich luy cuoi cung
    de xep hang toan cuc."""
    scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, doc) in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            doc_by_id.setdefault(doc_id, doc)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(doc_id, doc_by_id[doc_id], score) for doc_id, score in ordered]


def hybrid_search(
    store, corpus: BM25Corpus, query: str, k: int = 5, fetch_k: int = DEFAULT_FETCH_K
) -> list[Document]:
    """Ket hop BM25 + dense qua RRF, tra ve top-k Document (KHONG kem
    score) - cung dinh dang tra ve voi store.similarity_search(), de thay
    the truc tiep cho dense-only retriever trong app/chain.py ma khong doi
    interface phia goi."""
    sparse = bm25_search(corpus, query, fetch_k)
    dense = dense_search(store, query, fetch_k)
    fused = reciprocal_rank_fusion([sparse, dense])
    return [doc for _id, doc, _score in fused[:k]]
