### Task 6: `ui/streamlit_app.py` — chat UI gọi FastAPI

**Files:**
- Create: `ui/streamlit_app.py`
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: FastAPI `/chat` (đã có ở `app/api.py`) qua HTTP, env `API_URL` (mặc định `http://localhost:8000`).
- Produces: Streamlit app hiển thị chat, gọi `requests.post(f"{API_URL}/chat", ...)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_streamlit_app.py
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class FakeResponse:
    def __init__(self, payload):
        self._payload = payload
    def raise_for_status(self):
        pass
    def json(self):
        return self._payload

def test_chat_flow_renders_answer_and_sources():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    fake_response = FakeResponse({"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]})
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Chính sách nghỉ phép là gì?").run()

    last_message = at.chat_message[-1].markdown[0].value
    assert "12 ngày/năm." in last_message
    assert "hr/leave.md" in last_message
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_streamlit_app.py -v`
Expected: FAIL (chưa có `ui/streamlit_app.py`)

- [ ] **Step 3: Write minimal implementation**

```python
# ui/streamlit_app.py
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Chatbot cá nhân")
st.title("RAG Chatbot cá nhân")
st.caption(
    "Chatbot trả lời dựa trên tài liệu đã ingest. Đây là project cá nhân/demo, "
    "không phải tư vấn chính thức."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Nhập câu hỏi về tài liệu của bạn...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            resp = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            sources = ", ".join(data["sources"]) if data["sources"] else "không có"
            content = f"{data['answer']}\n\n*Nguồn: {sources}*"
        except requests.RequestException as exc:
            content = f"Lỗi khi gọi API: {exc}"
        st.markdown(content)

    st.session_state.messages.append({"role": "assistant", "content": content})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_streamlit_app.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add ui/streamlit_app.py tests/test_streamlit_app.py
git commit -m "feat: Streamlit chat UI calling FastAPI /chat"
```

## Global Constraints

- UI KHÔNG gọi trực tiếp Chroma/Ollama — chỉ gọi FastAPI qua HTTP (`API_URL`), giữ đúng phân tách trách nhiệm.
- Giữ toàn bộ 16 test cũ (Task 1-5) xanh cùng lúc.

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 5 commit trước, đừng re-init. Dùng `python3 -m pytest`.
- Cần cài nếu chưa có: `pip install streamlit`. Test dùng `streamlit.testing.v1.AppTest` — cần `ui/` chạy được từ thư mục gốc `/tmp/rag-chatbot-simple` (đường dẫn tương đối `"ui/streamlit_app.py"` trong test giả định pytest chạy tại rootdir đó, đã đúng với `pyproject.toml` hiện có).
- Nếu `AppTest` báo lỗi lạ về version Streamlit, đọc kỹ traceback trước khi đổi code — đây là framework test chính thức của Streamlit (`streamlit.testing.v1`), không phải thứ tự chế; nếu thực sự không chạy được do version, ghi rõ trong report và báo NEEDS_CONTEXT thay vì tự ý đổi sang cách test khác.
- Report (Write tool, đường dẫn Windows, chỉ ghi file không chạy code):
  `D:\Project\rag-chatbot-simple\docs\superpowers\reports\task-6-report.md`
  Gồm: việc đã làm, output pytest thật, trạng thái cài đặt, **đoạn review tự đánh giá 4-8 câu**, commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.
