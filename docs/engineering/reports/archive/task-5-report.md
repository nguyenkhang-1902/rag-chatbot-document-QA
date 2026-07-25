# Task 5 Report: FastAPI `/chat` and `/health` Endpoints

**Commit Hash:** `7213be1`

## Công việc đã hoàn thành

### Step 1: Viết tests thất bại
Đã tạo file `tests/test_api.py` với 3 test cases:
- `test_health_returns_ok`: Kiểm tra endpoint GET `/health` trả về `{"status": "ok"}` với status code 200
- `test_chat_returns_answer_and_sources`: Kiểm tra endpoint POST `/chat` nhận `{"question": str}` và trả về `{"answer": str, "sources": list[str]}`, với mock `chain_answer`
- `test_chat_rejects_missing_question`: Kiểm tra endpoint POST `/chat` reject request khi thiếu trường `question` (422 status)

### Step 2: Xác minh tests thất bại
Chạy `python3 -m pytest tests/test_api.py -v` → Kết quả: ERROR - `ModuleNotFoundError: No module named 'app.api'` (như mong đợi)

### Step 3: Viết implementation tối thiểu
Tạo file `app/api.py` với:
- FastAPI app initialization: `app = FastAPI(title="RAG Chatbot Simple")`
- Pydantic models: `ChatRequest` (nhận question), `ChatResponse` (trả answer + sources)
- Endpoint GET `/health`: Trả `{"status": "ok"}`
- Endpoint POST `/chat`: Nhận ChatRequest, gọi `chain_answer(question)`, trả ChatResponse

### Step 4: Xác minh tests thành công
Chạy `python3 -m pytest tests/ -v` → Kết quả: **16 passed** (3 API tests mới + 13 tests cũ)

### Step 5: Commit
```bash
git add app/api.py tests/test_api.py
git commit -m "feat: FastAPI /chat and /health endpoints"
```

## Output pytest thực tế

### Tests API (3 new tests)
```
tests/test_api.py::test_health_returns_ok PASSED                         [ 33%]
tests/test_api.py::test_chat_returns_answer_and_sources PASSED           [ 66%]
tests/test_api.py::test_chat_rejects_missing_question PASSED             [100%]
======================== 3 passed in 1.32s =========================
```

### Toàn bộ tests (16 tests)
```
tests/test_api.py::test_health_returns_ok PASSED                         [  6%]
tests/test_api.py::test_chat_returns_answer_and_sources PASSED           [ 12%]
tests/test_api.py::test_chat_rejects_missing_question PASSED             [ 18%]
tests/test_chain.py::test_format_docs_includes_source_prefix PASSED      [ 25%]
tests/test_chain.py::test_build_chain_returns_answer_and_context PASSED  [ 31%]
tests/test_chain.py::test_answer_returns_sorted_unique_sources PASSED    [ 37%]
tests/test_config.py::test_settings_defaults PASSED                      [ 43%]
tests/test_config.py::test_settings_env_override PASSED                  [ 50%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 56%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 62%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 68%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 75%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 81%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 87%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 93%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

======================== 16 passed in 1.54s ========================
```

## Trạng thái cài đặt

- **Python:** 3.10.12
- **Pytest:** 9.1.1
- **FastAPI:** Installed (via `pip install fastapi "uvicorn[standard]" httpx`)
- **Dependencies:** Đầy đủ, không có dependency conflicts
- **Environment:** Linux (workspace sandbox), `/tmp/rag-chatbot-simple` (git repo)

## Đoạn review tự đánh giá

Việc thực hiện Task 5 tuân thủ hoàn toàn TDD flow được định nghĩa trong brief: viết tests thất bại trước, sau đó code implementation tối thiểu để pass tests. Implementation FastAPI được thiết kế sạch sẽ, sử dụng Pydantic models để validate request/response, và mock `chain_answer` một cách hiệu quả trong tests. Tất cả 16 tests (3 mới + 13 cũ) đều pass, đảm bảo không có regression. Commit message tuân theo conventional commit format (`feat: ...`). Việc sử dụng `TestClient` từ FastAPI cho phép test endpoints mà không cần start server riêng, tiết kiệm resources. Một lưu ý nhỏ là có deprecation warning về httpx/starlette, nhưng đây là issue của dependencies, không ảnh hưởng functional tests.

## Files thay đổi

| File | Status | Changes |
|------|--------|---------|
| `app/api.py` | Created | 22 lines - FastAPI app + 2 endpoints + 2 Pydantic models |
| `tests/test_api.py` | Created | 24 lines - 3 test cases |

## Next Steps

Task 5 hoàn tất. Sẵn sàng cho Task 6 (likely: CLI/main entry point hoặc uvicorn server setup).
