# Fix pass — Important findings from final whole-branch review

## Brief

# Fix pass — Important findings from final whole-branch review

Nguồn: `D:\Project\rag-chatbot-simple\docs\engineering\reports\final-review.md`. 2 finding "Important" cần sửa, không có finding Critical.

## Fix A: `num_ctx` chưa set trên `ChatOllama` — rủi ro cắt ngữ cảnh âm thầm

`app/chain.py` hiện gọi `ChatOllama(base_url=..., model=...)` không set `num_ctx`, nên Ollama dùng mặc định 2048 — đúng rủi ro đã ghi trong spec mục 8 (trở ngại #2) nhưng chưa thực sự fix trong code.

**Sửa `app/config.py`:** thêm field `ollama_num_ctx: int = 4096` vào `Settings` (giữ nguyên các field khác).

**Sửa `app/chain.py`:** `get_llm()` truyền thêm `num_ctx=settings.ollama_num_ctx`:
```python
def get_llm() -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
    )
```

**Test (TDD — viết fail trước):** thêm vào `tests/test_config.py`:
```python
def test_settings_has_ollama_num_ctx_default():
    s = Settings(_env_file=None)
    assert s.ollama_num_ctx == 4096
```
Và thêm vào `tests/test_chain.py` (cần `from unittest.mock import patch` nếu chưa có):
```python
def test_get_llm_passes_num_ctx():
    from app.chain import get_llm
    with patch("app.chain.ChatOllama") as MockChatOllama:
        get_llm()
        MockChatOllama.assert_called_once_with(
            base_url="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            num_ctx=4096,
        )
```

**Cập nhật `.env.example`:** thêm dòng `OLLAMA_NUM_CTX=4096`.

## Fix B: `requirements.txt` dùng chung cho cả 2 image Docker — image `ui` kéo theo torch/sentence-transformers/chromadb không cần thiết

Tách thành 2 file, `requirements.txt` gốc giữ nguyên (dùng cho local dev: chạy ingest + toàn bộ test suite):

**Tạo `requirements-api.txt`** (mọi thứ `app/` cần — LangChain, Chroma, embedding, FastAPI):
```
fastapi>=0.115,<1.0
uvicorn[standard]>=0.32,<1.0
langchain>=0.3,<0.4
langchain-community>=0.3,<0.4
langchain-ollama>=0.2,<0.3
langchain-chroma>=0.1,<0.2
langchain-huggingface>=0.1,<0.2
langchain-text-splitters>=0.3,<0.4
chromadb>=0.5,<0.6
sentence-transformers>=3.0,<4.0
python-docx>=1.1,<2.0
docx2txt>=0.8,<0.9
pypdf>=5.0,<6.0
pydantic-settings>=2.5,<3.0
```

**Tạo `requirements-ui.txt`** (chỉ Streamlit UI cần):
```
streamlit>=1.40,<2.0
requests>=2.32,<3.0
```

**Sửa `Dockerfile.api`:** đổi dòng `COPY requirements.txt .` / `RUN pip install ... -r requirements.txt` thành dùng `requirements-api.txt`.

**Sửa `Dockerfile.ui`:** đổi dòng tương ứng thành dùng `requirements-ui.txt`.

**Test (TDD — viết fail trước):** thêm vào `tests/test_docker_compose.py`:
```python
def test_dockerfile_api_installs_slim_api_requirements():
    content = open("Dockerfile.api", encoding="utf-8").read()
    assert "requirements-api.txt" in content
    assert "requirements.txt " not in content and not content.strip().endswith("requirements.txt")

def test_dockerfile_ui_installs_slim_ui_requirements_only():
    content = open("Dockerfile.ui", encoding="utf-8").read()
    assert "requirements-ui.txt" in content
    with open("requirements-ui.txt", encoding="utf-8") as f:
        ui_reqs = f.read()
    assert "torch" not in ui_reqs and "chromadb" not in ui_reqs and "sentence-transformers" not in ui_reqs
```

(Điều chỉnh assertion nếu cần cho khớp đúng nội dung Dockerfile bạn viết ra — miễn giữ đúng tinh thần: Dockerfile.api dùng file requirements slim riêng cho api, Dockerfile.ui dùng file slim riêng cho ui, không cái nào dùng `requirements.txt` gốc (đầy đủ) nữa.)

## Sau khi sửa cả 2 fix

Chạy toàn bộ suite: `python3 -m pytest -v` — phải xanh hết (20 test cũ + 4 test mới = 24).

Commit (1 commit gộp cả 2 fix, hoặc 2 commit riêng — tuỳ bạn, miễn message rõ ràng):
```bash
git add -A
git commit -m "fix: set Ollama num_ctx explicitly, slim Docker requirements per service"
```

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 8 commit trước, đừng re-init.
- Report (Write tool, đường dẫn Windows):
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\fix-1-report.md`
  Gồm: việc đã sửa, pytest output đầy đủ (24 test), **đoạn review tự đánh giá 4-8 câu** (2 fix có thực sự giải quyết đúng finding không, còn rủi ro gì không), commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary (X/24), concern.

## Report

# Fix pass report — Important findings từ final review

Nguồn brief: `docs/engineering/reports/fix-1-brief.md`. 2 finding "Important" (không có Critical). Theo TDD: viết test fail trước, xác nhận fail, sửa code, xác nhận 24 test xanh, commit.

## Fix A: `num_ctx` chưa set trên `ChatOllama`

- `app/config.py`: thêm field `ollama_num_ctx: int = 4096` vào `Settings` (giữ nguyên các field khác).
- `app/chain.py`: `get_llm()` giờ truyền thêm `num_ctx=settings.ollama_num_ctx` khi khởi tạo `ChatOllama`.
- `.env.example`: thêm dòng `OLLAMA_NUM_CTX=4096`.
- Test mới:
  - `tests/test_config.py::test_settings_has_ollama_num_ctx_default` — kiểm tra default `4096`.
  - `tests/test_chain.py::test_get_llm_passes_num_ctx` — mock `app.chain.ChatOllama`, xác nhận được gọi với `base_url`, `model`, `num_ctx=4096` đúng như expect.
- Đã xác nhận cả 2 test fail trước khi sửa code (AttributeError cho test config vì field chưa tồn tại; AssertionError cho test chain vì call thiếu `num_ctx`), sau đó pass sau khi sửa `app/config.py` và `app/chain.py`.

## Fix B: `requirements.txt` dùng chung cho cả 2 Docker image

- Tạo `requirements-api.txt` — đầy đủ dependency mà `app/` cần (FastAPI, LangChain, langchain-ollama, langchain-chroma, langchain-huggingface, langchain-text-splitters, chromadb, sentence-transformers, python-docx, docx2txt, pypdf, pydantic-settings), copy nguyên nội dung từ brief.
- Tạo `requirements-ui.txt` — chỉ `streamlit` + `requests`.
- `requirements.txt` gốc giữ nguyên không đổi (vẫn dùng cho local dev: ingest + chạy toàn bộ test suite, bao gồm cả streamlit/pytest/httpx/pyyaml).
- `Dockerfile.api`: đổi `COPY requirements.txt .` / `RUN pip install ... -r requirements.txt` thành dùng `requirements-api.txt`.
- `Dockerfile.ui`: đổi tương ứng thành dùng `requirements-ui.txt`.
- README không cần sửa — dòng `pip install -r requirements.txt` ở đó nói về local dev, vẫn đúng vì `requirements.txt` gốc không đổi.
- Test mới trong `tests/test_docker_compose.py`:
  - `test_dockerfile_api_installs_slim_api_requirements` — assert `Dockerfile.api` chứa `requirements-api.txt` và không còn `COPY requirements.txt` / `-r requirements.txt` (bare, không suffix).
  - `test_dockerfile_ui_installs_slim_ui_requirements_only` — assert `Dockerfile.ui` chứa `requirements-ui.txt`, không còn reference tới `requirements.txt` gốc, và `requirements-ui.txt` không chứa `torch`, `chromadb`, `sentence-transformers`.
  - (Assertion đã điều chỉnh nhẹ so với brief — dùng `"COPY requirements.txt" not in content` và `"-r requirements.txt" not in content` thay vì check `endswith` — để tránh false-negative do khoảng trắng/newline, vẫn giữ đúng tinh thần: không Dockerfile nào còn dùng file requirements gốc.)
- Đã xác nhận cả 2 test fail trước khi sửa (Dockerfile.api/.ui vẫn còn `COPY requirements.txt .`), pass sau khi sửa 2 Dockerfile và tạo 2 file requirements mới.

## Kết quả pytest — toàn bộ suite (24 test)

```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
testpaths: tests
plugins: langsmith-0.10.9, anyio-4.14.2
collecting ... collected 24 items

tests/test_api.py::test_health_returns_ok PASSED                         [  4%]
tests/test_api.py::test_chat_returns_answer_and_sources PASSED           [  8%]
tests/test_api.py::test_chat_rejects_missing_question PASSED             [ 12%]
tests/test_chain.py::test_format_docs_includes_source_prefix PASSED      [ 16%]
tests/test_chain.py::test_build_chain_returns_answer_and_context PASSED  [ 20%]
tests/test_chain.py::test_answer_returns_sorted_unique_sources PASSED    [ 25%]
tests/test_chain.py::test_get_llm_passes_num_ctx PASSED                  [ 29%]
tests/test_config.py::test_settings_defaults PASSED                      [ 33%]
tests/test_config.py::test_settings_env_override PASSED                  [ 37%]
tests/test_config.py::test_settings_has_ollama_num_ctx_default PASSED    [ 41%]
tests/test_docker_compose.py::test_docker_compose_defines_only_api_and_ui_services PASSED [ 45%]
tests/test_docker_compose.py::test_api_service_configured_for_host_ollama PASSED [ 50%]
tests/test_docker_compose.py::test_ui_service_points_to_api_service PASSED [ 54%]
tests/test_docker_compose.py::test_dockerfile_api_installs_slim_api_requirements PASSED [ 58%]
tests/test_docker_compose.py::test_dockerfile_ui_installs_slim_ui_requirements_only PASSED [ 62%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 66%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 70%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 75%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 79%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 83%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 87%]
tests/test_streamlit_app.py::test_chat_flow_renders_answer_and_sources PASSED [ 91%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 95%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

=============================== warnings summary ===============================
../../sessions/keen-vibrant-allen/.local/lib/python3.10/site-packages/fastapi/testclient.py:1
  /sessions/keen-vibrant-allen/.local/lib/python3.10/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

tests/test_chain.py:3
  /tmp/rag-chatbot-simple/tests/test_chain.py:3: DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.
    from langchain_community.llms.fake import FakeListLLM

======================== 24 passed, 2 warnings in 1.96s ========================
```

20 test cũ + 4 test mới = 24, tất cả pass. 2 warning là deprecation cũ đã có từ trước (langchain-community sunset, httpx/starlette), không liên quan tới 2 fix này.

## Commit

- Hash: `0620b2586fc75352698a98174799239737dbbfe1`
- Message: `fix: set Ollama num_ctx explicitly, slim Docker requirements per service`
- 1 commit gộp cả 2 fix, trên nhánh `master` của repo tại `/tmp/rag-chatbot-simple` (repo trước đó có 8 commit, giờ là 9).
- `git status` sau commit: clean, không còn uncommitted change.
- Lưu ý: commit này gồm luôn `.superpowers/sdd/progress.md` — file này đã ở trạng thái "modified" (ghi nhận Task 1-8 hoàn tất) từ trước khi tôi bắt đầu phiên fix, không phải do 2 fix A/B tạo ra, nhưng brief yêu cầu `git add -A` nên đã được gộp vào cùng commit cho sạch working tree.

## Đoạn review tự đánh giá

Cả 2 fix đều giải quyết đúng root cause đã nêu trong finding, không chỉ vá triệu chứng. Fix A đưa `num_ctx` thành một field cấu hình tường minh có default 4096 (thay vì default ngầm 2048 của Ollama) và test `test_get_llm_passes_num_ctx` khẳng định chắc chắn giá trị này được truyền tới constructor `ChatOllama` — nên không còn khả năng "âm thầm" quay lại 2048 nếu code bị sửa nhầm sau này, vì test sẽ đỏ ngay. Rủi ro còn lại: 4096 vẫn là con số chọn theo kinh nghiệm, không phải đo thực tế từ corpus tài liệu của dự án — nếu context thực tế (top-k chunk + prompt + câu hỏi) vượt 4096 token thì vẫn bị cắt, chỉ là ngưỡng cao hơn trước, chưa phải "an toàn tuyệt đối"; và giá trị này không được validate runtime là Ollama server thực sự tôn trọng nó (test chỉ mock ChatOllama, không có integration test chạy Ollama thật). Fix B tách đúng theo ranh giới dependency: `requirements-api.txt` giữ toàn bộ stack nặng (torch kéo theo từ sentence-transformers, chromadb) cho image `api`, `requirements-ui.txt` chỉ còn streamlit+requests cho image `ui` — test đã assert tường minh cả việc Dockerfile không còn reference `requirements.txt` gốc lẫn việc file ui không chứa 3 package nặng nhất. Rủi ro còn lại ở Fix B: tôi không build thực tế 2 Docker image để đo dung lượng trước/sau (không có Docker daemon trong sandbox này) nên "giảm size" mới được xác nhận gián tiếp qua nội dung file text, chưa qua build thật; cũng chưa kiểm tra version pin giữa `requirements.txt` gốc và `requirements-api.txt`/`requirements-ui.txt` có bị lệch nhau về sau nếu một trong 3 file được update riêng lẻ mà quên đồng bộ — đây là rủi ro bảo trì dài hạn, không phải bug ngay bây giờ vì nội dung hiện tại nhất quán.

## Ghi chú ngoài phạm vi 2 fix

Trong lúc thao tác tôi vô tình dùng Write tool tạo nhầm 1 file `requirements-api.txt` tại `D:\Project\rag-chatbot-simple\requirements-api.txt` (bản mirror cũ/stale trên Windows, không phải repo làm việc chính) trước khi nhận ra công cụ Write không trỏ tới `/tmp/rag-chatbot-simple`. Đã thử xoá qua bash nhưng mount đó không cho phép `rm` (Operation not permitted) dù cho phép tạo file. File thừa này nằm ngoài repo git đang dùng (`/tmp/rag-chatbot-simple`, nơi commit thật đã được tạo) nên không ảnh hưởng tới kết quả test/commit của fix pass này, nhưng nên được dọn thủ công nếu cần giữ sạch thư mục mirror đó.
