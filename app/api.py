import secrets
from urllib.parse import quote

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.chain import answer as chain_answer
from app.chain import clear_semantic_cache, prepare_stream_answer, refresh_bm25_corpus
from app.config import settings

app = FastAPI(title="RAG Chatbot Simple")


def _verify_admin_api_key(x_admin_api_key: str | None = Header(default=None)) -> None:
    """Xac thuc co ban cho endpoint quan tri qua header X-Admin-Api-Key -
    chi bat khi settings.admin_api_key duoc cau hinh (None = tat, giu hanh
    vi cu cho dev/test khong can setup them). Dung secrets.compare_digest
    (constant-time) thay vi == de tranh timing attack (thoi gian so sanh
    string thuong lo ra it nhieu ky tu dau da khop hay chua)."""
    if settings.admin_api_key is None:
        return
    if x_admin_api_key is None or not secrets.compare_digest(x_admin_api_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Thieu hoac sai X-Admin-Api-Key")

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    result = chain_answer(request.question)
    return ChatResponse(**result)

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """Streaming: tra ve text/plain chunk theo thoi gian thuc thay vi doi
    toan bo cau tra loi xong (xem app/chain.py::prepare_stream_answer) -
    giam thoi gian nguoi dung nhin thay ky tu dau tien (TTFT).

    Sources tra ve qua HTTP header "X-Sources" (chuoi CSV, vd "a.md,b.md",
    tung ten duoc percent-encode vi header chi nhan latin-1 - client phai unquote)
    thay vi nhet vao body - header co san NGAY luc bat dau response (retrieval
    da chay xong truoc do trong prepare_stream_answer, chi phan sinh token
    la con lazy), nen client doc duoc nguon trich dan ma khong phai doi
    stream chay xong hay goi THEM 1 request /chat rieng (se tinh phi
    retrieval+LLM lan 2 neu semantic cache dang tat)."""
    sources, generator = prepare_stream_answer(request.question)
    return StreamingResponse(
        generator,
        media_type="text/plain",
        headers={"X-Sources": ",".join(quote(s) for s in sources)},
    )

@app.post("/admin/reindex", dependencies=[Depends(_verify_admin_api_key)])
def reindex():
    """Goi TU BEN NGOAI (qua HTTP) sau khi app/ingest.py::ingest() chay xong
    - ingest la 1 tien trinh CLI rieng (`python -m app.ingest`), KHONG chia
    se RAM voi tien trinh server dang chay uvicorn nay, nen goi ham cung
    process trong ingest() (refresh_bm25_corpus()) KHONG co tac dung gi len
    server dang phuc vu chatbot. Endpoint nay la cau noi qua HTTP de "bao"
    cho dung tien trinh server can lam moi cache.

    Lam 2 viec: (1) invalidate BM25 corpus cache (dang cu, thieu chunk vua
    ingest o nhanh tu khoa cua hybrid search - xem app/hybrid_retriever.py),
    (2) xoa semantic cache (co the dang giu cau tra loi SAI theo noi dung
    CU - xem app/chain.py::clear_semantic_cache). KHONG dung reset_vectorstore_
    cache(): Chroma tu doc du lieu moi nhat tu dia moi lan query (khong
    phai snapshot cache nhu BM25/semantic cache), nen khong can reload lai -
    reload lai embedding model (BGE-m3) se ton chi phi khong can thiet va
    tung gay crash native tren Windows khi lam sai (xem app/vectorstore.py)."""
    refresh_bm25_corpus()
    clear_semantic_cache()
    return {"status": "reindexed"}
