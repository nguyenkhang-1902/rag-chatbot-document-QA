from unittest.mock import patch
import pytest
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableLambda
from langchain_community.llms.fake import FakeListLLM
from langchain_core.documents import Document

import app.chain as chain_module
from app.chain import (
    answer,
    build_chain,
    format_docs,
    get_retriever,
    refresh_bm25_corpus,
    stream_answer,
)
from app.config import settings


@pytest.fixture(autouse=True)
def _reset_chain_module_caches(monkeypatch):
    """Moi test bat dau/ket thuc voi BM25 corpus cache, semantic cache va
    reranker cache rong - tranh 1 test ro ri state sang test khac qua bien
    module-level (_bm25_corpus_cache, _semantic_cache_holder,
    _reranker_cache).

    Ep settings.use_reranker=False mac dinh cho MOI test (bat ke .env cua
    may dang chay dang de gi - phat hien 2026-07-25: sau khi bat
    USE_RERANKER=true trong .env de dung that, 6 test trong file nay bat dau
    fail vi tu nhien di qua nhanh reranker that (can torch that, khong co
    trong sandbox verify) ma khong test nao chu dinh test dieu do. Test
    KHONG duoc phep phu thuoc .env cua nguoi chay - test nao muon test
    reranker=True phai tu monkeypatch rieng (da co san o cac test lien quan
    Reranker/get_retriever_applies_reranker...), monkeypatch trong test se
    override dung gia tri nay vi cung 1 monkeypatch fixture instance."""
    monkeypatch.setattr(settings, "use_reranker", False)
    chain_module._bm25_corpus_cache["corpus"] = None
    chain_module._semantic_cache_holder["cache"] = None
    chain_module.reset_reranker_cache()
    yield
    chain_module._bm25_corpus_cache["corpus"] = None
    chain_module._semantic_cache_holder["cache"] = None
    chain_module.reset_reranker_cache()

def test_format_docs_includes_source_prefix():
    docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    result = format_docs(docs)
    assert "[hr/leave.md]" in result
    assert "12 ngày/năm" in result

def test_build_chain_returns_answer_and_context():
    fake_docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    fake_retriever = RunnableLambda(lambda q: fake_docs)
    fake_llm = FakeListLLM(responses=["Nhân viên được nghỉ 12 ngày/năm."])

    chain = build_chain(fake_retriever, fake_llm)
    result = chain.invoke("Chính sách nghỉ phép là gì?")

    assert result["answer"] == "Nhân viên được nghỉ 12 ngày/năm."
    assert result["context"] == fake_docs

def _make_docs(n: int, content_len: int = 100) -> list:
    return [
        Document(page_content="X" * content_len, metadata={"source": f"d{i}.md"})
        for i in range(n)
    ]

def test_fit_context_to_budget_keeps_all_docs_when_under_budget():
    docs = _make_docs(3)
    kept = chain_module._fit_context_to_budget(docs, "câu hỏi", num_ctx=100_000)
    assert kept == docs

def test_fit_context_to_budget_drops_least_relevant_chunks_when_over_budget():
    """docs da duoc retriever/reranker sap xep GIAM DAN do lien quan - ham
    phai cat tu CUOI (chunk it lien quan nhat), giu nguyen thu tu phan con
    lai. 3 doc "d{i}.md" noi dung 100 ky tu: format_docs() dai 325 ky tu
    (~81 token uoc tinh), 2 doc dau dai 216 ky tu (~54 token). Chon
    PROMPT_TEMPLATE_OVERHEAD_TOKENS(300) + COMPLETION_RESERVE_TOKENS(512)
    + num_ctx=872, cau hoi rong -> ngan sach con lai cho context = 60 token,
    du de giu 2 doc (54 <= 60) nhung khong du cho 3 doc (81 > 60)."""
    docs = _make_docs(3)
    kept = chain_module._fit_context_to_budget(docs, "", num_ctx=872)
    assert kept == docs[:2]

def test_fit_context_to_budget_always_keeps_at_least_one_chunk():
    docs = _make_docs(3)
    kept = chain_module._fit_context_to_budget(docs, "", num_ctx=0)
    assert len(kept) == 1
    assert kept[0] == docs[0]

def test_fit_context_to_budget_logs_warning_only_when_truncating(caplog):
    docs = _make_docs(3)

    with caplog.at_level("WARNING", logger="app.chain"):
        chain_module._fit_context_to_budget(docs, "câu hỏi", num_ctx=100_000)
    assert caplog.records == []

    with caplog.at_level("WARNING", logger="app.chain"):
        chain_module._fit_context_to_budget(docs, "", num_ctx=872)
    assert any("vuot ngan sach" in r.getMessage() for r in caplog.records)

def test_build_chain_truncates_context_when_over_budget(monkeypatch):
    docs = _make_docs(3)
    monkeypatch.setattr(chain_module.settings, "ollama_num_ctx", 872)
    fake_retriever = RunnableLambda(lambda q: docs)
    fake_llm = FakeListLLM(responses=["ok"])

    chain = build_chain(fake_retriever, fake_llm)
    result = chain.invoke("")

    # context tra ve phai la ban DA CAT (khop voi nhung gi that su dua vao
    # prompt) - de sources tinh tu day (xem answer()) khong trich dan
    # nham chunk da bi loai.
    assert result["context"] == docs[:2]

def test_answer_returns_sorted_unique_sources(monkeypatch):
    fake_docs = [
        Document(page_content="a", metadata={"source": "hr/leave.md"}),
        Document(page_content="b", metadata={"source": "hr/leave.md"}),
        Document(page_content="c", metadata={"source": "legal/nda.md"}),
    ]

    class FakeStore:
        def as_retriever(self, search_kwargs=None):
            return RunnableLambda(lambda q: fake_docs)

        def get(self, include=None):
            # Store rong (khong co chunk nao) - build_bm25_corpus() se tra
            # ve corpus.bm25=None, get_retriever() tu dong fallback ve
            # as_retriever() (dense-only) ben tren, dung nhu Chroma that
            # khi collection rong.
            return {"documents": [], "metadatas": []}

    monkeypatch.setattr("app.chain.get_vectorstore", lambda: FakeStore())
    monkeypatch.setattr("app.chain.get_llm", lambda: FakeListLLM(responses=["Trả lời mẫu."]))

    result = answer("câu hỏi bất kỳ")

    assert result["answer"] == "Trả lời mẫu."
    assert result["sources"] == ["hr/leave.md", "legal/nda.md"]

class _ZeroSignalEmbeddings:
    """Embedding gia tra ve CUNG 1 vector cho MOI text (giong
    _ConstantEmbeddings trong test_hybrid_retriever.py) - dense retrieval
    hoan toan khong phan biet duoc gi. Dung de chung minh get_retriever()
    dua vao nhanh BM25 (that) de tim dung tai lieu chua tu khoa hiem."""

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def _store_with_docs(tmp_path, texts_and_sources, embeddings=None):
    store = Chroma(
        collection_name="chain_hybrid_test",
        embedding_function=embeddings or _ZeroSignalEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    texts, sources = zip(*texts_and_sources)
    metadatas = [{"source": s, "content_hash": f"hash-{i}"} for i, s in enumerate(sources)]
    store.add_texts(list(texts), metadatas=metadatas)
    return store


def test_get_retriever_uses_hybrid_search_to_find_rare_keyword(tmp_path):
    store = _store_with_docs(
        tmp_path,
        [
            ("Quy trình duyệt chi phí công tác hàng tháng", "b.md"),
            ("Chính sách nghỉ phép năm 12 ngày", "c.md"),
            ("Hoá đơn số MSHD-88214 đã thanh toán đủ", "a.md"),
        ],
    )
    retriever = get_retriever(store)

    results = retriever.invoke("MSHD-88214")

    assert any("MSHD-88214" in doc.page_content for doc in results)


def test_get_retriever_falls_back_to_dense_only_when_hybrid_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    store = _store_with_docs(
        tmp_path,
        [
            ("Quy trình duyệt chi phí công tác hàng tháng", "b.md"),
            ("Hoá đơn số MSHD-88214 đã thanh toán đủ", "a.md"),
        ],
    )
    retriever = get_retriever(store)

    # Hybrid tat -> dua vao dense (embedding gia, khong phan biet duoc) ->
    # KHONG con dam bao tim dung tai lieu chua tu khoa hiem nua, khac han
    # test truoc (hybrid bat). Chi kiem tra retriever van chay duoc, tra
    # ve dung so luong ung vien mong doi - khong assert noi dung cu the.
    results = retriever.invoke("MSHD-88214")

    assert len(results) == 2  # store chi co 2 doc, khong du de dat retriever_top_k=4


def test_get_retriever_applies_reranker_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "use_reranker", True)

    class _FakeReranker:
        def __init__(self, model_name=None):
            pass

        def rerank(self, query, documents, top_k):
            # Danh dau ro rang reranker DA duoc goi (dao nguoc thu tu) de
            # phan biet voi ket qua hybrid_search goc.
            return list(reversed(documents))[:top_k]

    monkeypatch.setattr(chain_module, "Reranker", _FakeReranker)

    store = _store_with_docs(
        tmp_path,
        [
            ("Quy trình duyệt chi phí công tác hàng tháng", "b.md"),
            ("Hoá đơn số MSHD-88214 đã thanh toán đủ", "a.md"),
        ],
    )
    retriever = get_retriever(store)
    hybrid_only = chain_module.hybrid_search(
        store, chain_module._get_or_build_bm25_corpus(store), "chi phí", k=settings.hybrid_fetch_k
    )

    results = retriever.invoke("chi phí")

    assert [d.metadata["source"] for d in results] == [
        d.metadata["source"] for d in list(reversed(hybrid_only))[: settings.retriever_top_k]
    ]


def test_get_retriever_reuses_cached_reranker_instance_across_calls(tmp_path, monkeypatch):
    """Cung loi da tung fix cho get_vectorstore()/get_embeddings() (native
    crash tren Windows do tai lai BGE-m3 moi request): Reranker (CrossEncoder,
    cung nang) khong duoc tao MOI moi lan goi get_retriever(), phai dung
    chung 1 instance qua cac request khac nhau trong cung 1 process."""
    monkeypatch.setattr(settings, "use_reranker", True)

    build_count = {"n": 0}

    class _FakeReranker:
        def __init__(self, model_name=None):
            build_count["n"] += 1

        def rerank(self, query, documents, top_k):
            return documents[:top_k]

    monkeypatch.setattr(chain_module, "Reranker", _FakeReranker)

    store = _store_with_docs(tmp_path, [("nội dung A", "a.md"), ("nội dung B", "b.md")])

    get_retriever(store).invoke("a")
    get_retriever(store).invoke("b")
    get_retriever(store).invoke("c")

    assert build_count["n"] == 1, "Reranker phai duoc tao 1 lan duy nhat, khong phai moi lan goi get_retriever()"


def test_reset_reranker_cache_forces_rebuild_on_next_call(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "use_reranker", True)

    build_count = {"n": 0}

    class _FakeReranker:
        def __init__(self, model_name=None):
            build_count["n"] += 1

        def rerank(self, query, documents, top_k):
            return documents[:top_k]

    monkeypatch.setattr(chain_module, "Reranker", _FakeReranker)

    store = _store_with_docs(tmp_path, [("nội dung A", "a.md")])
    get_retriever(store).invoke("a")
    chain_module.reset_reranker_cache()
    get_retriever(store).invoke("a")

    assert build_count["n"] == 2


class _GateEmbeddings:
    """Embedding gia CO SAN vector cho tung cau/doc co dinh - dieu khien
    THANG diem confidence (similarity_search_with_relevance_scores) tra ve
    cho tung cau hoi, dung de test co che gate reranker (settings.
    reranker_gate_threshold) trong get_retriever(). Khac _ZeroSignalEmbeddings
    (luon 1 vector) vi gate can diem PHAN BIET duoc cao/thap co chu dich."""

    _MAP = {
        "tài liệu duy nhất": [1.0, 0.0, 0.0],
        "câu hỏi giống hệt tài liệu": [1.0, 0.0, 0.0],  # -> confidence cao
        "câu hỏi hoàn toàn khác chủ đề": [0.0, 1.0, 0.0],  # -> confidence thap
    }

    def embed_documents(self, texts):
        return [self._MAP[t] for t in texts]

    def embed_query(self, text):
        return self._MAP[text]


class _CountingFakeReranker:
    """Reranker gia dem so lan .rerank() DUOC GOI (khac _FakeReranker o cac
    test tren, chi quan tam ket qua) - dung de kiem chung gate co THUC SU
    bo qua reranker hay khong, khong chi kiem tra ket qua cuoi cung."""

    def __init__(self, model_name=None):
        self.rerank_calls = 0

    def rerank(self, query, documents, top_k):
        self.rerank_calls += 1
        return list(reversed(documents))[:top_k]


def _gate_test_store(tmp_path):
    store = Chroma(
        collection_name="chain_gate_test",
        embedding_function=_GateEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["tài liệu duy nhất"], metadatas=[{"source": "a.md", "content_hash": "h1"}])
    return store


def test_get_retriever_gate_threshold_none_preserves_always_rerank_behavior(tmp_path, monkeypatch):
    """Mac dinh reranker_gate_threshold=None phai GIU NGUYEN hanh vi cu:
    luon goi reranker khi use_reranker=True, bat ke dense confidence cao
    hay thap - khong doi hanh vi cho nguoi chua tung bat gate."""
    monkeypatch.setattr(settings, "use_reranker", True)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "reranker_gate_threshold", None)

    fake = _CountingFakeReranker()
    monkeypatch.setattr(chain_module, "Reranker", lambda model_name=None: fake)

    store = _gate_test_store(tmp_path)
    retriever = get_retriever(store)
    retriever.invoke("câu hỏi giống hệt tài liệu")  # confidence se rat cao neu gate bat

    assert fake.rerank_calls == 1


def test_get_retriever_skips_reranker_when_dense_confidence_above_threshold(tmp_path, monkeypatch):
    """Gate BAT + dense confidence >= nguong (cau hoi giong het tai lieu
    duy nhat trong store) -> KHONG goi reranker, tiet kiem latency dung nhu
    thiet ke (xem app/config.py::reranker_gate_threshold)."""
    monkeypatch.setattr(settings, "use_reranker", True)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "reranker_gate_threshold", 0.5)

    fake = _CountingFakeReranker()
    monkeypatch.setattr(chain_module, "Reranker", lambda model_name=None: fake)

    store = _gate_test_store(tmp_path)
    retriever = get_retriever(store)
    retriever.invoke("câu hỏi giống hệt tài liệu")

    assert fake.rerank_calls == 0


def test_get_retriever_still_reranks_when_dense_confidence_below_threshold(tmp_path, monkeypatch):
    """Gate BAT + dense confidence < nguong (cau hoi lac de hoan toan so
    voi tai lieu duy nhat trong store) -> VAN goi reranker, vi dense mo ho/
    khong dang tin, dung y thiet ke gate (chi bo qua khi THUC SU tu tin)."""
    monkeypatch.setattr(settings, "use_reranker", True)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "reranker_gate_threshold", 0.5)

    fake = _CountingFakeReranker()
    monkeypatch.setattr(chain_module, "Reranker", lambda model_name=None: fake)

    store = _gate_test_store(tmp_path)
    retriever = get_retriever(store)
    retriever.invoke("câu hỏi hoàn toàn khác chủ đề")

    assert fake.rerank_calls == 1


def test_get_retriever_gate_falls_back_to_rerank_when_store_lacks_scores(tmp_path, monkeypatch):
    """Store khong ho tro similarity_search_with_relevance_scores (vd test
    double/store cu) -> dense_search_with_scores() tra ve [] -> gate phai
    AN TOAN giu active_reranker = reranker (van rerank), khong doan mu bo
    qua reranker khi khong co diem de xet."""
    monkeypatch.setattr(settings, "use_reranker", True)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "reranker_gate_threshold", 0.5)

    fake = _CountingFakeReranker()
    monkeypatch.setattr(chain_module, "Reranker", lambda model_name=None: fake)

    fake_docs = [Document(page_content="a", metadata={"source": "a.md", "content_hash": "h1"})]

    class _NoScoreStore:
        def as_retriever(self, search_kwargs=None):
            return RunnableLambda(lambda q: fake_docs)

        def get(self, include=None):
            return {"documents": [], "metadatas": []}

        def similarity_search_with_relevance_scores(self, query, k):
            raise NotImplementedError

    retriever = get_retriever(_NoScoreStore())
    retriever.invoke("bất kỳ")

    assert fake.rerank_calls == 1


def test_refresh_bm25_corpus_forces_rebuild_on_next_retriever_call(tmp_path):
    store = _store_with_docs(tmp_path, [("nội dung A", "a.md")])
    get_retriever(store)  # build lan 1, luu vao cache
    assert chain_module._bm25_corpus_cache["corpus"] is not None

    refresh_bm25_corpus()

    assert chain_module._bm25_corpus_cache["corpus"] is None


class _CacheFixedVectors:
    """Embedding gia CO SAN vector cho tung cau hoi - biet truoc chinh xac
    cosine similarity giua cau goc va cau paraphrase (0.98 > threshold
    mac dinh 0.95 -> phai HIT cache)."""

    _MAP = {
        "nghỉ phép bao nhiêu ngày một năm": [1.0, 0.0, 0.0],
        "cho tôi biết số ngày nghỉ phép mỗi năm": [0.98, 0.19899, 0.0],
    }

    def embed_documents(self, texts):
        return [[0.0, 0.0, 1.0] for _ in texts]

    def embed_query(self, text):
        return self._MAP[text]


def test_answer_semantic_cache_hit_skips_second_llm_call(tmp_path, monkeypatch):
    store = Chroma(
        collection_name="chain_cache_test",
        embedding_function=_CacheFixedVectors(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", True)
    # Dung CHUNG 1 instance FakeListLLM cho ca 2 lan goi answer() (khong
    # tao moi trong lambda) - de response[1] chi con lay duoc NEU LLM thuc
    # su bi goi lan 2 (cache MISS). Neu lambda tao FakeListLLM moi moi lan
    # get_llm() duoc goi, response luon reset ve dau tien -> khong con test
    # duoc gi ca (bug tim ra khi viet test nay).
    shared_llm = FakeListLLM(responses=["Trả lời 1", "Trả lời 2"])
    monkeypatch.setattr(chain_module, "get_llm", lambda: shared_llm)

    first = answer("nghỉ phép bao nhiêu ngày một năm")
    second = answer("cho tôi biết số ngày nghỉ phép mỗi năm")

    assert first["answer"] == "Trả lời 1"
    assert second["answer"] == "Trả lời 1"  # cache hit


class _UnrelatedThenFirst(_CacheFixedVectors):
    _MAP = {
        **_CacheFixedVectors._MAP,
        "câu hỏi hoàn toàn khác chủ đề": [0.0, 1.0, 0.0],
    }


def test_answer_semantic_cache_miss_on_unrelated_question_calls_llm_again(tmp_path, monkeypatch):
    store = Chroma(
        collection_name="chain_cache_miss_test",
        embedding_function=_UnrelatedThenFirst(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", True)
    shared_llm = FakeListLLM(responses=["Trả lời 1", "Trả lời 2"])
    monkeypatch.setattr(chain_module, "get_llm", lambda: shared_llm)

    first = answer("nghỉ phép bao nhiêu ngày một năm")
    second = answer("câu hỏi hoàn toàn khác chủ đề")

    assert first["answer"] == "Trả lời 1"
    assert second["answer"] == "Trả lời 2"  # cache miss - phai goi LLM lan 2


def test_stream_answer_yields_chunks_and_populates_cache(tmp_path, monkeypatch):
    store = Chroma(
        collection_name="chain_stream_test",
        embedding_function=_CacheFixedVectors(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", True)
    monkeypatch.setattr(chain_module, "get_llm", lambda: FakeListLLM(responses=["Trả lời stream"]))

    chunks = list(stream_answer("nghỉ phép bao nhiêu ngày một năm"))

    assert "".join(chunks) == "Trả lời stream"
    # Da luu vao cache sau khi stream xong - cau paraphrase phai hit ngay,
    # tra ve toan bo (khong con "stream" tung phan vi da co san).
    second = list(stream_answer("cho tôi biết số ngày nghỉ phép mỗi năm"))
    assert "".join(second) == "Trả lời stream"


def test_clear_semantic_cache_empties_existing_cache_instance(tmp_path, monkeypatch):
    from app.chain import clear_semantic_cache

    store = Chroma(
        collection_name="chain_clear_cache_test",
        embedding_function=_CacheFixedVectors(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", True)
    monkeypatch.setattr(
        chain_module, "get_llm", lambda: FakeListLLM(responses=["Trả lời 1", "Trả lời 2"])
    )

    answer("nghỉ phép bao nhiêu ngày một năm")  # tao 1 entry trong cache
    assert len(chain_module._semantic_cache_holder["cache"]) == 1

    clear_semantic_cache()

    assert len(chain_module._semantic_cache_holder["cache"]) == 0


def test_clear_semantic_cache_noop_when_cache_never_built():
    from app.chain import clear_semantic_cache

    assert chain_module._semantic_cache_holder["cache"] is None
    clear_semantic_cache()  # khong duoc crash du cache chua tung duoc tao
    assert chain_module._semantic_cache_holder["cache"] is None


def test_prepare_stream_answer_returns_sources_before_generator_consumed(tmp_path, monkeypatch):
    """Sources phai co san NGAY khi goi ham (truoc khi iterate generator) -
    day la ly do ham nay ton tai (khac stream_answer() cu, "khoa" sources
    ben trong generator) - app/api.py can gia tri nay de dat HTTP header
    TRUOC khi bat dau tra streaming response."""
    from app.chain import prepare_stream_answer

    store = Chroma(
        collection_name="chain_prepare_stream_test",
        embedding_function=_CacheFixedVectors(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", False)
    monkeypatch.setattr(chain_module, "get_llm", lambda: FakeListLLM(responses=["Trả lời stream"]))

    sources, generator = prepare_stream_answer("nghỉ phép bao nhiêu ngày một năm")

    assert sources == ["a.md"]  # co san TRUOC khi dung toi generator
    assert "".join(generator) == "Trả lời stream"


def test_prepare_stream_answer_truncates_context_when_over_budget(monkeypatch):
    """Cung 1 logic _fit_context_to_budget() voi build_chain() (xem
    test_build_chain_truncates_context_when_over_budget) - sources tra ve
    phai khop voi chunk THAT SU con lai sau khi cat, khong phai toan bo
    chunk retriever tra ve ban dau."""
    from app.chain import prepare_stream_answer

    docs = _make_docs(3)
    monkeypatch.setattr(settings, "use_semantic_cache", False)
    monkeypatch.setattr(settings, "ollama_num_ctx", 872)
    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: object())
    monkeypatch.setattr(chain_module, "get_retriever", lambda store: RunnableLambda(lambda q: docs))
    monkeypatch.setattr(chain_module, "get_llm", lambda: FakeListLLM(responses=["ok"]))

    sources, _generator = prepare_stream_answer("")

    assert sources == ["d0.md", "d1.md"]  # d2.md bi cat vi vuot ngan sach context


def test_prepare_stream_answer_cache_hit_skips_retrieval_and_reuses_cached_sources(tmp_path, monkeypatch):
    """Cache HIT phai bo qua HOAN TOAN retrieval (giu dung toi uu goc cua
    semantic cache) - sources lay thang tu payload da cache, khong goi lai
    get_retriever()."""
    from app.chain import prepare_stream_answer

    store = Chroma(
        collection_name="chain_prepare_stream_cache_test",
        embedding_function=_CacheFixedVectors(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    store.add_texts(["nội dung bất kỳ"], metadatas=[{"source": "a.md", "content_hash": "h1"}])

    monkeypatch.setattr(chain_module, "get_vectorstore", lambda: store)
    monkeypatch.setattr(settings, "use_hybrid_search", False)
    monkeypatch.setattr(settings, "use_semantic_cache", True)
    monkeypatch.setattr(chain_module, "get_llm", lambda: FakeListLLM(responses=["Trả lời 1", "Trả lời 2"]))

    # Lan 1: cache MISS, populate cache voi sources ["a.md"].
    answer("nghỉ phép bao nhiêu ngày một năm")

    def _boom(*args, **kwargs):
        raise AssertionError("khong duoc goi get_retriever() khi cache HIT")

    monkeypatch.setattr(chain_module, "get_retriever", _boom)

    # Lan 2 (paraphrase, cache HIT): khong duoc dung toi get_retriever().
    sources, generator = prepare_stream_answer("cho tôi biết số ngày nghỉ phép mỗi năm")

    assert sources == ["a.md"]
    assert "".join(generator) == "Trả lời 1"


def test_get_llm_passes_num_ctx():
    # Doc truc tiep tu settings (thay vi hardcode ten model) - tranh test
    # bi lech khoi .env that (phat hien: .env dang dat qwen2.5:3b-instruct
    # trong khi test truoc do hardcode 7b-instruct, gay fail khong lien
    # quan gi den code dang sua).
    from app.chain import get_llm
    from app.config import settings
    with patch("app.chain.ChatOllama") as MockChatOllama:
        get_llm()
        MockChatOllama.assert_called_once_with(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            num_ctx=settings.ollama_num_ctx,
        )
