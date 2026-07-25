from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.hybrid_retriever import (
    BM25Corpus,
    bm25_search,
    build_bm25_corpus,
    dense_search,
    dense_search_with_scores,
    hybrid_search,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_lowercases_and_strips_vietnamese_diacritics():
    # Bo dau (khong giu nguyen) - xem docstring _strip_diacritics trong
    # app/hybrid_retriever.py: phat hien thuc te tren gold set case-04 la
    # cau hoi go KHONG dau se khong khop duoc tu trong tai lieu CO dau neu
    # giu nguyen dau, lam BM25 Recall@4 tu 100% tut xuong 61.1%.
    assert tokenize("Điều 15. Nghỉ phép NĂM") == ["dieu", "15", "nghi", "phep", "nam"]


def test_tokenize_makes_accented_and_unaccented_query_match_same_tokens():
    # Day la muc dich chinh cua _strip_diacritics: nguoi dung go KHONG dau
    # ("thoi gian") van phai ra CUNG token voi tai lieu CO dau ("thời gian").
    assert tokenize("Thời gian làm thêm giờ") == tokenize("Thoi gian lam them gio")


def test_tokenize_handles_dd_specially_since_nfd_does_not_decompose_it():
    # "đ" (U+0111) la 1 ky tu goc rieng, KHONG phai "d" + dau ket hop nhu
    # cac nguyen am co dau khac - unicodedata.normalize("NFD", ...) khong
    # tu tach duoc, phai .replace() thu cong truoc (da lam trong
    # _strip_diacritics) - test nay bat loi neu ai do lo xoa buoc replace.
    assert tokenize("Điều") == tokenize("Dieu")


class _ConstantEmbeddings:
    """Embedding gia tra ve CUNG 1 vector cho MOI text - mo phong truong
    hop dense retrieval khong co tin hieu phan biet gi ca (cosine similarity
    luon = 1.0 voi moi cap) - dung de chung minh BM25/hybrid van tim dung
    tai lieu chua tu khoa hiem trong khi dense-only hoan toan khong the
    phan biet duoc (khong phai benchmark dinh luong that - can embedding
    that BGE-m3 chay tren may nguoi dung, xem
    scripts/quality_fixtures/eval_large_doc_recall.py)."""

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def _build_store(tmp_path, texts_and_sources, embeddings=None):
    store = Chroma(
        collection_name="test",
        embedding_function=embeddings or _ConstantEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    texts, sources = zip(*texts_and_sources)
    metadatas = [{"source": s, "content_hash": f"hash-{i}"} for i, s in enumerate(sources)]
    store.add_texts(list(texts), metadatas=metadatas)
    return store


def test_build_bm25_corpus_skips_chunks_without_content_hash(tmp_path):
    store = Chroma(
        collection_name="test",
        embedding_function=_ConstantEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["có hash"], metadatas=[{"content_hash": "h1"}])
    store.add_texts(["không có hash"], metadatas=[{}])

    corpus = build_bm25_corpus(store)

    assert corpus.ids == ["h1"]
    assert len(corpus.documents) == 1


def test_bm25_search_finds_exact_rare_keyword_match(tmp_path):
    store = _build_store(
        tmp_path,
        [
            ("Hoá đơn số MSHD-88214 đã thanh toán đủ", "a.md"),
            ("Quy trình duyệt chi phí công tác hàng tháng", "b.md"),
            ("Chính sách nghỉ phép năm 12 ngày", "c.md"),
        ],
    )
    corpus = build_bm25_corpus(store)

    results = bm25_search(corpus, "MSHD-88214", k=3)

    assert results, "BM25 phải tìm thấy ít nhất 1 kết quả"
    top_id, top_doc = results[0]
    assert "MSHD-88214" in top_doc.page_content


def test_reciprocal_rank_fusion_combines_two_rankings():
    doc_a = Document(page_content="A")
    doc_b = Document(page_content="B")

    # "a": hang 1 o sparse, KHONG xuat hien o dense.
    # "b": hang 2 o sparse (kem hon a), NHUNG cung hang 1 o dense.
    # RRF phai xep "b" tren "a" vi diem la TONG qua ca 2 nhanh - xuat hien
    # (du kem hon 1 bac) o CA HAI nhanh cong diem nhieu hon xuat sac o
    # DUY NHAT 1 nhanh. Verify bang tay: score(a) = 1/61 ~= 0.01639;
    # score(b) = 1/62 + 1/61 ~= 0.03252 -> b > a ro rang, khong mo ho.
    sparse = [("a", doc_a), ("b", doc_b)]
    dense = [("b", doc_b)]

    fused = reciprocal_rank_fusion([sparse, dense], rrf_k=60)
    order = [doc_id for doc_id, _doc, _score in fused]

    assert order[0] == "b"
    assert order[1] == "a"


def test_dense_search_skips_chunks_without_content_hash(tmp_path):
    store = Chroma(
        collection_name="test",
        embedding_function=_ConstantEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["có hash"], metadatas=[{"content_hash": "h1"}])
    store.add_texts(["không có hash"], metadatas=[{}])

    results = dense_search(store, "bất kỳ", k=5)

    assert [doc_id for doc_id, _doc in results] == ["h1"]


class _VaryingEmbeddings:
    """Embedding gia lap tra ve vector KHAC NHAU theo tung doan text co
    dinh (khac _ConstantEmbeddings o tren, co chu dich luon tra ve CUNG 1
    vector) - dung de kiem tra dense_search_with_scores() tra ve diem
    confidence PHAN BIET duoc giua tai lieu giong/khong giong cau hoi."""

    _VECTORS = {
        "câu hỏi test": [1.0, 0.0, 0.0],
        "tài liệu liên quan sát": [0.9, 0.1, 0.0],
        "tài liệu không liên quan": [0.0, 1.0, 0.0],
    }

    def embed_documents(self, texts):
        return [self._VECTORS.get(t, [0.0, 0.0, 1.0]) for t in texts]

    def embed_query(self, text):
        return self._VECTORS.get(text, [0.0, 0.0, 1.0])


def test_dense_search_with_scores_ranks_more_similar_doc_higher(tmp_path):
    store = Chroma(
        collection_name="test",
        embedding_function=_VaryingEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(
        ["tài liệu liên quan sát", "tài liệu không liên quan"],
        metadatas=[{"content_hash": "h1"}, {"content_hash": "h2"}],
    )

    results = dense_search_with_scores(store, "câu hỏi test", k=2)

    assert [doc_id for doc_id, _doc, _score in results][0] == "h1"
    scores = {doc_id: score for doc_id, _doc, score in results}
    assert scores["h1"] > scores["h2"]


def test_dense_search_with_scores_returns_empty_when_store_lacks_relevance_scores():
    class _NoScoreStore:
        def similarity_search_with_relevance_scores(self, query, k):
            raise NotImplementedError

    assert dense_search_with_scores(_NoScoreStore(), "bất kỳ", k=3) == []


def test_hybrid_search_finds_rare_keyword_doc_that_constant_dense_embedding_cannot_rank(tmp_path):
    """Kich ban: dense embedding (gia lap bang _ConstantEmbeddings) khong co
    kha nang phan biet tai lieu nao lien quan (moi vector giong het nhau,
    cosine luon = 1.0) - dense-only retriever chi tra ve theo thu tu noi
    bo cua Chroma, khong theo do lien quan that. BM25 (that, khong gia lap)
    van tim dung tai lieu chua tu khoa hiem "MSHD-88214". Hybrid (RRF ca 2
    nhanh) phai giu duoc tai lieu dung o dau ket qua nho nhanh BM25, du
    nhanh dense khong dong gop tin hieu gi huu ich."""
    store = _build_store(
        tmp_path,
        [
            ("Quy trình duyệt chi phí công tác hàng tháng", "b.md"),
            ("Chính sách nghỉ phép năm 12 ngày", "c.md"),
            ("Kiểm kê tài sản định kỳ cuối năm", "d.md"),
            ("Hoá đơn số MSHD-88214 đã thanh toán đủ", "a.md"),
            ("Phụ cấp thâm niên chi trả hàng tháng", "e.md"),
        ],
    )
    corpus = build_bm25_corpus(store)

    results = hybrid_search(store, corpus, "MSHD-88214", k=2)

    assert any("MSHD-88214" in doc.page_content for doc in results)


def test_hybrid_search_returns_dense_match_when_bm25_has_no_keyword_overlap(tmp_path):
    """Chieu nguoc lai: query dien dat khac hoan toan tu vung tai lieu (BM25
    khong khop tu nao -> tra ve rong) nhung dense (dung _FixedVectorEmbeddings
    that biet truoc cosine) van chon dung. Hybrid phai giu lai ket qua tu
    nhanh dense trong truong hop nay - chung minh hybrid khong lam MAT tin
    hieu dense khi BM25 khong dong gop duoc gi."""

    class _FixedVectors:
        _MAP = {
            "chính sách làm việc từ xa": [1.0, 0.0, 0.0],
            "câu hỏi hoàn toàn không chung từ nào": [1.0, 0.0, 0.0],
            "tài liệu không liên quan chủ đề khác": [0.0, 1.0, 0.0],
        }

        def embed_documents(self, texts):
            return [self._MAP[t] for t in texts]

        def embed_query(self, text):
            return self._MAP[text]

    store = _build_store(
        tmp_path,
        [
            ("chính sách làm việc từ xa", "remote.md"),
            ("tài liệu không liên quan chủ đề khác", "other.md"),
        ],
        embeddings=_FixedVectors(),
    )
    corpus = build_bm25_corpus(store)

    results = hybrid_search(
        store, corpus, "câu hỏi hoàn toàn không chung từ nào", k=1
    )

    assert results and results[0].metadata["source"] == "remote.md"
