from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.chain import answer as chain_answer
from app.chain import stream_answer as chain_stream_answer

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
    toan bo cau tra loi xong (xem app/chain.py::stream_answer). Khong tra
    ve "sources" kem theo (client can nguon trich dan van dung /chat
    thuong) - danh doi don gian de giu response streaming la text thuan,
    khong phai lam giao thuc SSE/JSON-lines rieng cho phien ban dau."""
    return StreamingResponse(chain_stream_answer(request.question), media_type="text/plain")
