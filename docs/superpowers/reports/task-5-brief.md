### Task 5: `api.py` — FastAPI `/chat` + `/health`

**Files:**
- Create: `app/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `answer` (từ `app/chain.py`, imported as `chain_answer`).
- Produces: FastAPI `app` với `GET /health -> {"status": "ok"}`, `POST /chat` nhận `{"question": str}` trả `{"answer": str, "sources": list[str]}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_api.py
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)

def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

def test_chat_returns_answer_and_sources():
    fake_result = {"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]}
    with patch("app.api.chain_answer", return_value=fake_result) as mock_answer:
        resp = client.post("/chat", json={"question": "Chính sách nghỉ phép?"})

    assert resp.status_code == 200
    assert resp.json() == fake_result
    mock_answer.assert_called_once_with("Chính sách nghỉ phép?")

def test_chat_rejects_missing_question():
    resp = client.post("/chat", json={})
    assert resp.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.api'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/api.py
from fastapi import FastAPI
from pydantic import BaseModel

from app.chain import answer as chain_answer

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_api.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api.py
git commit -m "feat: FastAPI /chat and /health endpoints"
```

## Global Constraints

- Không auth/RBAC — endpoint `/chat` không có xác thực (đúng phạm vi spec).
- Giữ toàn bộ 13 test cũ (Task 1-4) xanh cùng lúc.

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 4 commit trước, đừng re-init. Dùng `python3 -m pytest`.
- Cần cài nếu chưa có: `pip install fastapi "uvicorn[standard]" httpx` (httpx cần cho `TestClient`).
- Report (Write tool, đường dẫn Windows, chỉ ghi file không chạy code):
  `D:\Project\rag-chatbot-simple\docs\superpowers\reports\task-5-report.md`
  Gồm: việc đã làm, output pytest thật, trạng thái cài đặt, **đoạn review tự đánh giá 4-8 câu**, commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.
