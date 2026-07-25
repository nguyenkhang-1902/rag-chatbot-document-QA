from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

from app.config import settings
from app.hybrid_retriever import build_bm25_corpus, hybrid_search
from app.reranker import Reranker
from app.semantic_cache import SemanticCache
from app.vectorstore import get_vectorstore

PROMPT = ChatPromptTemplate.from_template(
    "Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu được cung cấp dưới đây. "
    "Chỉ dùng thông tin trong context, nếu không có thông tin hãy nói rõ là không tìm thấy "
    "trong tài liệu. Trả lời bằng ngôn ngữ của câu hỏi.\n\n"
    "Context:\n{context}\n\nCâu hỏi: {question}\nTrả lời:"
)

# BM25 corpus cache o cap module - tranh quet lai TOAN BO Chroma (store.get)
# moi lan goi answer() (vd moi request FastAPI trong 1 server song lau).
# Chi rebuild khi goi refresh_bm25_corpus() (nen goi sau moi lan ingest
# xong) - giong nguyen tac Chroma dense index cung khong tu dong reindex.
_bm25_corpus_cache: dict = {"corpus": None}

# Semantic cache singleton - 1 cache dung chung cho ca process (RAM-only,
# xem app/semantic_cache.py). Tach rieng khoi _bm25_corpus_cache vi vong
# doi khac nhau (cache cau tra loi nen clear dinh ky/theo TTL rieng, BM25
# corpus chi can rebuild khi co du lieu moi).
_semantic_cache_holder: dict = {"cache": None}

# Reranker singleton - CUNG mot loi (va nguy hiem tuong tu) voi
# get_vectorstore()/get_embeddings() truoc khi co cache o app/vectorstore.py:
# Reranker.__init__ re (chi luu model_name), nhung Reranker.rerank() lazy-
# load CrossEncoder (model nang, tai tu HuggingFace) O LAN GOI DAU TIEN cua
# CHINH INSTANCE do. Neu get_retriever() tao Reranker(...) MOI moi lan goi
# (tuc moi request answer()/stream_answer()), CrossEncoder se bi tai lai tu
# dau O MOI REQUEST khi settings.use_reranker=True - giong het bug native
# crash (0xC0000005) tren Windows da fix cho BGE-m3 embeddings, chi khac
# model. Cache theo model_name (settings.reranker_model co the doi giua cac
# lan goi trong test).
_reranker_cache: dict = {"instance": None, "model_name": None}


def format_docs(docs: list) -> str:
    """Ghép nội dung chunk kèm nguồn để đưa vào prompt, phục vụ trích dẫn."""
    return "\n\n".join(f"[{doc.metadata.get('source', '?')}] {doc.page_content}" for doc in docs)


def get_llm() -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
    )


def refresh_bm25_corpus() -> None:
    """Goi sau moi lan ingest (them/xoa/sua document) de lan goi
    get_retriever() tiep theo build lai BM25 index tu du lieu moi nhat.
    KHONG tu dong - giong Chroma cung can add_documents() roi moi query
    duoc du lieu moi, khong co co che "watch" tu dong trong project nay."""
    _bm25_corpus_cache["corpus"] = None


def _get_or_build_bm25_corpus(store):
    if _bm25_corpus_cache["corpus"] is None:
        try:
            _bm25_corpus_cache["corpus"] = build_bm25_corpus(store)
        except Exception:
            # Store khong ho tro .get() (vd test double) hoac loi bat ky -
            # fallback dense-only ben duoi, khong lam crash answer().
            return None
    return _bm25_corpus_cache["corpus"]


def _get_or_build_reranker() -> Reranker:
    """Tra ve Reranker dung chung cho ca process, chi tao moi (va do do
    chi tai CrossEncoder that su moi) khi chua co san hoac settings.
    reranker_model da doi kem theo lan goi truoc."""
    if (
        _reranker_cache["instance"] is None
        or _reranker_cache["model_name"] != settings.reranker_model
    ):
        _reranker_cache["instance"] = Reranker(settings.reranker_model)
        _reranker_cache["model_name"] = settings.reranker_model
    return _reranker_cache["instance"]


def reset_reranker_cache() -> None:
    """Xoa reranker cache - goi khi doi settings.reranker_model luc runtime
    (hiem) hoac trong test de dam bao cach ly giua cac test."""
    _reranker_cache["instance"] = None
    _reranker_cache["model_name"] = None


def get_retriever(store) -> RunnableLambda:
    """Runnable: question(str) -> list[Document]. Thu tu ap dung (moi buoc
    la optional qua settings, mac dinh: hybrid BAT, reranker TAT):
      1. Hybrid search (BM25+dense qua RRF, app/hybrid_retriever.py) neu
         settings.use_hybrid_search VA store co du lieu that build duoc
         BM25 corpus - fallback dense-only (store.similarity_search) neu
         khong (store rong, chunk thieu content_hash, hoac store khong ho
         tro .get()).
      2. Reranker (cross-encoder, app/reranker.py) neu settings.use_reranker
         - can retrieve NHIEU ung vien hon (hybrid_fetch_k thay vi
         retriever_top_k) o buoc 1 de reranker co du lua chon truoc khi
         cat con retriever_top_k cuoi cung."""
    reranker = _get_or_build_reranker() if settings.use_reranker else None
    candidate_k = settings.hybrid_fetch_k if reranker is not None else settings.retriever_top_k

    corpus = _get_or_build_bm25_corpus(store) if settings.use_hybrid_search else None
    use_hybrid = corpus is not None and corpus.bm25 is not None

    def _search(question: str) -> list:
        if use_hybrid:
            candidates = hybrid_search(
                store, corpus, question, k=candidate_k, fetch_k=settings.hybrid_fetch_k
            )
        else:
            # Fallback dense-only qua as_retriever() (khong goi thang
            # similarity_search) - giu dong nhat interface voi ban truoc
            # khi chua co hybrid search, de cac store/test double chi cai
            # dat as_retriever() (khong bat buoc similarity_search) van
            # hoat dong binh thuong.
            candidates = store.as_retriever(search_kwargs={"k": candidate_k}).invoke(question)

        if reranker is not None:
            return reranker.rerank(question, candidates, top_k=settings.retriever_top_k)
        return candidates

    return RunnableLambda(_search)


def _get_semantic_cache(store):
    """Tra ve SemanticCache dung chung, hoac None neu tat/store khong co
    embeddings lo ra ngoai (vd test double don gian) - khong crash."""
    if not settings.use_semantic_cache:
        return None
    embeddings = getattr(store, "embeddings", None)
    if embeddings is None:
        return None
    if _semantic_cache_holder["cache"] is None:
        _semantic_cache_holder["cache"] = SemanticCache(
            embeddings,
            threshold=settings.semantic_cache_threshold,
            max_entries=settings.semantic_cache_max_entries,
        )
    return _semantic_cache_holder["cache"]


def build_chain(retriever, llm):
    """LCEL chain: retrieve 1 lần, trả về {'context', 'question', 'answer'} để vừa sinh
    câu trả lời vừa lấy được nguồn trích dẫn mà không phải gọi retriever 2 lần."""
    return RunnableParallel(context=retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
        answer=(
            (lambda x: {"context": format_docs(x["context"]), "question": x["question"]})
            | PROMPT
            | llm
            | StrOutputParser()
        )
    )


def answer(question: str) -> dict:
    """Trả lời + danh sách nguồn trích dẫn duy nhất, đã sắp xếp. Dùng cho
    FastAPI /chat. Kiem tra semantic cache TRUOC (Case moi) - cache hit bo
    qua toan bo retrieval+generation, tra ve ngay ket qua da cache."""
    store = get_vectorstore()
    cache = _get_semantic_cache(store)

    if cache is not None:
        cached = cache.get(question)
        if cached is not None:
            return cached

    retriever = get_retriever(store)
    chain = build_chain(retriever, get_llm())
    result = chain.invoke(question)
    sources = sorted({doc.metadata.get("source", "?") for doc in result["context"]})
    payload = {"answer": result["answer"], "sources": sources}

    if cache is not None:
        cache.put(question, payload)
    return payload


def stream_answer(question: str):
    """Generator sinh cau tra loi TUNG PHAN (streaming) thay vi doi model
    sinh xong toan bo roi tra 1 lan - giam thoi gian nguoi dung nhin thay
    ky tu dau tien (TTFT), du TONG thoi gian sinh khong doi (van phai sinh
    het token). Cache hit -> yield ngay toan bo cau tra loi cache (khong
    con gi de "stream" vi da co san, nhung van nhanh hon nhieu vi bo qua
    ca retrieval lan goi LLM)."""
    store = get_vectorstore()
    cache = _get_semantic_cache(store)

    if cache is not None:
        cached = cache.get(question)
        if cached is not None:
            yield cached["answer"]
            return

    retriever = get_retriever(store)
    docs = retriever.invoke(question)
    context = format_docs(docs)
    prompt_value = PROMPT.invoke({"context": context, "question": question})
    llm = get_llm()

    chunks: list[str] = []
    for token in llm.stream(prompt_value):
        text = token.content if hasattr(token, "content") else str(token)
        if text:
            chunks.append(text)
            yield text

    if cache is not None:
        sources = sorted({doc.metadata.get("source", "?") for doc in docs})
        cache.put(question, {"answer": "".join(chunks), "sources": sources})
