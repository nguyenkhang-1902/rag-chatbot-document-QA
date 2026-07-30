from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.chain import answer as chain_answer
from app.chain import clear_semantic_cache, prepare_stream_answer, refresh_bm25_corpus

app = FastAPI(title="RAG Chatbot Simple")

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

    Sources tra ve qua HTTP header "X-Sources" (chuoi CSV, vd "a.md,b.md")
    thay vi nhet vao body - header co san NGAY luc bat dau response (retrieval
    da chay xong truoc do trong prepare_stream_answer, chi phan sinh token
    la con lazy), nen client doc duoc nguon trich dan ma khong phai doi
    stream chay xong hay goi THEM 1 request /chat rieng (se tinh phi
    retrieval+LLM lan 2 neu semantic cache dang tat)."""
    sources, generator = prepare_stream_answer(request.question)
    return StreamingResponse(
        generator,
        media_type="text/plain",
        headers={"X-Sources": ",".join(sources)},
    )

@app.post("/admin/reindex")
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
