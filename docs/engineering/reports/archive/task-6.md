# Task 6: `ui/streamlit_app.py` — chat UI gọi FastAPI

## Brief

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
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\task-6-report.md`
  Gồm: việc đã làm, output pytest thật, trạng thái cài đặt, **đoạn review tự đánh giá 4-8 câu**, commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.

## Report

# Task 6 Report — `ui/streamlit_app.py` (Streamlit chat UI gọi FastAPI)

## Việc đã làm

1. Xác nhận baseline trước khi bắt đầu: `cd /tmp/rag-chatbot-simple && python3 -m pytest -q` → **16 passed** (Tasks 1-5, đúng như kỳ vọng, git đã có 5 commit sẵn).
2. Cài `streamlit` (chưa có trong môi trường): `pip install streamlit` → cài thành công **streamlit 1.59.2** cùng các dependency liên quan (altair, pydeck, pyarrow, gitpython, watchdog, v.v). Không sửa `requirements.txt`/`pyproject.toml` vì brief không yêu cầu (không có bước "pin dependency" trong Task 6; giữ nguyên phạm vi tối thiểu).
3. Viết test thất bại trước (Step 1), đúng y nguyên nội dung trong brief: `tests/test_streamlit_app.py` — dùng `streamlit.testing.v1.AppTest`, mock `ui.streamlit_app.requests.post` bằng `FakeResponse`, gửi câu hỏi qua `at.chat_input[0].set_value(...).run()`, rồi assert nội dung trong `at.chat_message[-1].markdown[0].value`.
4. Chạy test để xác nhận FAIL (Step 2): `python3 -m pytest tests/test_streamlit_app.py -v` → FAIL với `FileNotFoundError: File not found at /tmp/rag-chatbot-simple/tests/ui/streamlit_app.py`. Đây là fail đúng lý do (chưa có implementation), không phải lỗi framework — xem mục "Điều tra AppTest" bên dưới để giải thích tại sao đường dẫn trong traceback lại có `tests/ui/...` thay vì `ui/...`.
5. Viết implementation tối thiểu (Step 3), đúng y nguyên nội dung trong brief: `ui/streamlit_app.py` — đọc `API_URL` từ env (mặc định `http://localhost:8000`), render lịch sử chat từ `st.session_state.messages`, nhận input qua `st.chat_input`, gọi `requests.post(f"{API_URL}/chat", ...)`, format `answer` + `*Nguồn: ...*`, xử lý `requests.RequestException`. UI không import/gọi trực tiếp Chroma hay Ollama — chỉ gọi FastAPI qua HTTP, đúng Global Constraint.
6. Chạy lại test đích (Step 4): `python3 -m pytest tests/test_streamlit_app.py -v` → **PASSED** ngay lần đầu, không cần sửa gì thêm ở implementation lẫn test.
7. Chạy toàn bộ test suite: `python3 -m pytest -v` → **17 passed** (16 test cũ của Task 1-5 + 1 test mới của Task 6), không có test nào bị vỡ.
8. Commit (Step 5): `git add ui/streamlit_app.py tests/test_streamlit_app.py && git commit -m "feat: Streamlit chat UI calling FastAPI /chat"`.

## Điều tra AppTest (quirk version-specific, không phải bug code)

Brief cảnh báo rằng `AppTest` (Streamlit 1.59.2 ở đây) có thể có quirk theo version. Khi chạy Step 2 (trước khi tạo `ui/streamlit_app.py`), traceback báo:

```
FileNotFoundError: File not found at /tmp/rag-chatbot-simple/tests/ui/streamlit_app.py
```

Đường dẫn có vẻ lạ (`tests/ui/...` thay vì `ui/...`). Tôi đã đọc source thật của `AppTest.from_file` (`streamlit/testing/v1/app_test.py`) thay vì đoán:

```python
script_path = Path(script_path)
if script_path.is_file():
    path = script_path
else:
    # Attempt to find the test file calling this method, so the
    # path can be relative to there.
    stack = traceback.StackSummary.extract(traceback.walk_stack(None))
    filepath = Path(stack[1].filename)
    path = filepath.parent / script_path
return AppTest(path, default_timeout=default_timeout)
```

Cơ chế: `from_file` thử `Path("ui/streamlit_app.py").is_file()` **tương đối theo cwd của tiến trình** trước; nếu không tìm thấy (đúng lúc đó vì file implementation chưa tồn tại), nó fallback sang tìm tương đối theo thư mục chứa file test gọi nó (`tests/`) — đó là lý do traceback ở Step 2 hiện `tests/ui/streamlit_app.py`. Đây **không phải lỗi test hay cần sửa test** — chỉ là hành vi fallback tìm-file khi file chưa tồn tại. Vì pytest chạy tại rootdir `/tmp/rag-chatbot-simple` (theo `pyproject.toml`, `pythonpath = ["."]`, `testpaths = ["tests"]`), cwd của tiến trình pytest là rootdir, nên một khi `ui/streamlit_app.py` được tạo ở đúng vị trí gốc, nhánh `is_file()` đầu tiên sẽ khớp ngay — đúng như thực tế đã xảy ra ở Step 4 (PASS ngay, không cần đổi gì). Kết luận: **không cần sửa test, không cần sửa implementation để né quirk này** — brief đã đúng.

## Trạng thái cài đặt

- Môi trường trước đó **chưa có** `streamlit` → đã cài qua `pip install streamlit`, phiên bản cài được: **streamlit 1.59.2**.
- Không cần cài thêm gì khác; `requests` đã có sẵn từ Task 5 (app/api dùng FastAPI + TestClient, requests không phải dependency test của app nhưng có sẵn trong site-packages, dùng trực tiếp trong `ui/streamlit_app.py`).

## Output pytest thật

Test đích (Step 4):
```
tests/test_streamlit_app.py::test_chat_flow_renders_answer_and_sources PASSED [100%]
1 passed in 0.62s
```

Toàn bộ suite sau khi thêm Task 6 (17 test):
```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0 -- /usr/bin/python3
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
testpaths: tests
plugins: langsmith-0.10.9, anyio-4.14.2
collecting ... collected 17 items

tests/test_api.py::test_health_returns_ok PASSED                         [  5%]
tests/test_api.py::test_chat_returns_answer_and_sources PASSED           [ 11%]
tests/test_api.py::test_chat_rejects_missing_question PASSED             [ 17%]
tests/test_chain.py::test_format_docs_includes_source_prefix PASSED      [ 23%]
tests/test_chain.py::test_build_chain_returns_answer_and_context PASSED  [ 29%]
tests/test_chain.py::test_answer_returns_sorted_unique_sources PASSED    [ 35%]
tests/test_config.py::test_settings_defaults PASSED                      [ 41%]
tests/test_config.py::test_settings_env_override PASSED                  [ 47%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 52%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 58%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 64%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 70%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 76%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 82%]
tests/test_streamlit_app.py::test_chat_flow_renders_answer_and_sources PASSED [ 88%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 94%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

=============================== warnings summary ===============================
../../sessions/keen-vibrant-allen/.local/lib/python3.10/site-packages/fastapi/testclient.py:1
  StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
tests/test_chain.py:2
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained.

======================== 17 passed, 2 warnings in 2.18s ========================
```

Hai warning trên đều là warning cũ có từ trước Task 6 (đã xuất hiện trong baseline 16 test trước khi tôi chạm vào code), không liên quan đến thay đổi của Task 6.

## Đoạn review tự đánh giá

Code implementation và test được chép lại đúng y nguyên (verbatim) từ brief, không có sửa đổi nào ở logic hay ở test — vì test chạy PASS ngay từ lần đầu tiên sau khi tạo `ui/streamlit_app.py`, không có "quirk version-specific" nào thực sự cần né trong lần chạy này (streamlit 1.59.2 chạy `AppTest`/`chat_input`/`chat_message` đúng như brief giả định). Điểm tôi có phần chưa chắc chắn là hành vi fallback path-resolution của `AppTest.from_file` khi file chưa tồn tại (Step 2) — traceback ban đầu trông "lạ" (`tests/ui/streamlit_app.py`) nên tôi đã chủ động đọc source thật của `app_test.py` thay vì đoán, và xác nhận đây chỉ là cơ chế tìm file theo stack-trace khi `is_file()` lần đầu fail, không phải bug hay điều cần sửa test. Về mặt tuân thủ ràng buộc toàn cục: `ui/streamlit_app.py` chỉ gọi `requests.post` tới `API_URL`/`/chat`, không import `chromadb`/`langchain`/Ollama trực tiếp — đúng phân tách trách nhiệm UI/API. Rủi ro nhỏ tôi muốn nêu: file `ui/` không có `__init__.py` (không được yêu cầu trong brief), Python coi đây là "namespace package" (PEP 420) nên `unittest.mock.patch("ui.streamlit_app.requests.post", ...)` vẫn import và patch được bình thường — đã verify bằng cách chạy test thật, không phải suy đoán. Không có gì cần báo BLOCKED hay NEEDS_CONTEXT; toàn bộ 17 test (16 cũ + 1 mới) xanh, đã commit.

## Commit hash

`49a4691` — "feat: Streamlit chat UI calling FastAPI /chat"

(Lịch sử commit đầy đủ sau Task 6:)
```
49a4691 feat: Streamlit chat UI calling FastAPI /chat
7213be1 feat: FastAPI /chat and /health endpoints
adda22c feat: LCEL retrieval chain with single-pass citation
b1f7e5d feat: document loaders, splitter, ingest CLI
5034a35 feat: embedding and Chroma vectorstore wiring
be385d5 chore: init repo, docs/spec+plan, ledger
```
