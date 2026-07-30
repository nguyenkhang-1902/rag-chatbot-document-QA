# Task 7: Docker packaging — `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`

## Brief

### Task 7: Docker packaging — `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`

**Files:**
- Create: `Dockerfile.api`
- Create: `Dockerfile.ui`
- Create: `docker-compose.yml`
- Test: `tests/test_docker_compose.py`

**Interfaces:**
- Consumes: `app/api.py`, `ui/streamlit_app.py`, `requirements.txt` (đã có).
- Produces: 2 image Docker (`api`, `ui`) build qua `docker-compose up`; Ollama **không** có service riêng, container `api` gọi `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_docker_compose.py
import yaml

def test_docker_compose_defines_only_api_and_ui_services():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert set(config["services"].keys()) == {"api", "ui"}
    assert "ollama" not in config["services"]

def test_api_service_configured_for_host_ollama():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_env = config["services"]["api"]["environment"]
    assert "OLLAMA_BASE_URL=http://host.docker.internal:11434" in api_env
    assert config["services"]["api"]["extra_hosts"] == ["host.docker.internal:host-gateway"]

def test_ui_service_points_to_api_service():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["services"]["ui"]["environment"] == ["API_URL=http://api:8000"]
    assert config["services"]["ui"]["depends_on"] == ["api"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_docker_compose.py -v`
Expected: FAIL with `FileNotFoundError: [Errno 2] No such file or directory: 'docker-compose.yml'`

- [ ] **Step 3: Write minimal implementation**

```dockerfile
# Dockerfile.api
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

```dockerfile
# Dockerfile.ui
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ui/ ./ui/

EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
```

```yaml
# docker-compose.yml
services:
  api:
    build:
      context: .
      dockerfile: Dockerfile.api
    ports:
      - "8000:8000"
    environment:
      - OLLAMA_BASE_URL=http://host.docker.internal:11434
      - CHROMA_PATH=/data/chroma_db
    volumes:
      - ./chroma_db:/data/chroma_db
    extra_hosts:
      - "host.docker.internal:host-gateway"

  ui:
    build:
      context: .
      dockerfile: Dockerfile.ui
    ports:
      - "8501:8501"
    environment:
      - API_URL=http://api:8000
    depends_on:
      - api
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_docker_compose.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add Dockerfile.api Dockerfile.ui docker-compose.yml tests/test_docker_compose.py
git commit -m "feat: Docker packaging for api+ui, Ollama stays on host"
```

## Global Constraints

- Ollama KHÔNG có service trong `docker-compose.yml` — chạy native trên host, chỉ 2 service `api`/`ui` được container hoá.
- Giữ toàn bộ 17 test cũ xanh cùng lúc.

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 6 commit trước, đừng re-init. Dùng `python3 -m pytest`.
- Cần cài nếu chưa có: `pip install pyyaml`.
- KHÔNG có Docker daemon trong sandbox này (`docker` command không tồn tại) — không cần và không thể `docker build`/`docker-compose up` thật, chỉ cần file đúng cú pháp YAML và đúng nội dung theo test. Đừng cố chạy `docker` — sẽ báo lỗi "command not found", đó là bình thường, bỏ qua.
- Report (Write tool, đường dẫn Windows, chỉ ghi file không chạy code):
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\task-7-report.md`
  Gồm: việc đã làm, output pytest thật, **đoạn review tự đánh giá 4-8 câu**, commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.

## Report

# Task 7 Report: Docker Packaging — `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`

## Summary
Successfully implemented Docker packaging for the RAG chatbot with separate containerized services for API and UI. Ollama remains on the host machine as designed. All 20 tests (17 prior + 3 new Docker tests) pass.

## Work Completed

### Step 1: Write Failing Tests
Created `tests/test_docker_compose.py` with three test cases:
- `test_docker_compose_defines_only_api_and_ui_services`: Verifies only api and ui services exist, no ollama service
- `test_api_service_configured_for_host_ollama`: Validates API service environment and host configuration for Ollama
- `test_ui_service_points_to_api_service`: Confirms UI service depends on API and uses correct API URL

### Step 2: Verify Tests Fail
Tests failed as expected with `FileNotFoundError: [Errno 2] No such file or directory: 'docker-compose.yml'`

### Step 3: Create Docker Files
Created three configuration files:

**Dockerfile.api**
- Base image: python:3.11-slim
- Installs dependencies from requirements.txt
- Copies app/ directory
- Exposes port 8000
- Runs uvicorn server

**Dockerfile.ui**
- Base image: python:3.11-slim
- Installs dependencies from requirements.txt
- Copies ui/ directory
- Exposes port 8501
- Runs Streamlit app

**docker-compose.yml**
- Services: api, ui (no ollama service)
- API service:
  - Builds from Dockerfile.api
  - Maps port 8000:8000
  - Environment: OLLAMA_BASE_URL=http://host.docker.internal:11434, CHROMA_PATH=/data/chroma_db
  - Extra hosts: host.docker.internal:host-gateway
  - Volume: ./chroma_db:/data/chroma_db
- UI service:
  - Builds from Dockerfile.ui
  - Maps port 8501:8501
  - Environment: API_URL=http://api:8000
  - Depends on: api service

### Step 4: Verify Tests Pass
All three new Docker tests now pass successfully.

### Step 5: Commit Changes
```
git add Dockerfile.api Dockerfile.ui docker-compose.yml tests/test_docker_compose.py
git commit -m "feat: Docker packaging for api+ui, Ollama stays on host"
```

## Test Results

### Full Test Suite Output
```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
testpaths: tests
plugins: langsmith-0.10.9, anyio-4.14.2
collected 20 items

tests/test_api.py::test_health_returns_ok PASSED                         [  5%]
tests/test_api.py::test_chat_returns_answer_and_sources PASSED           [ 10%]
tests/test_api.py::test_chat_rejects_missing_question PASSED             [ 15%]
tests/test_chain.py::test_format_docs_includes_source_prefix PASSED      [ 20%]
tests/test_chain.py::test_build_chain_returns_answer_and_context PASSED  [ 25%]
tests/test_chain.py::test_answer_returns_sorted_unique_sources PASSED    [ 30%]
tests/test_config.py::test_settings_defaults PASSED                      [ 35%]
tests/test_config.py::test_settings_env_override PASSED                  [ 40%]
tests/test_docker_compose.py::test_docker_compose_defines_only_api_and_ui_services PASSED [ 45%]
tests/test_docker_compose.py::test_api_service_configured_for_host_ollama PASSED [ 50%]
tests/test_docker_compose.py::test_ui_service_points_to_api_service PASSED [ 55%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 60%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 65%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 70%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 75%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 80%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 85%]
tests/test_streamlit_app.py::test_chat_flow_renders_answer_and_sources PASSED [ 90%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 95%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

======================== 20 passed in 2.27s ========================
```

## Self-Review

The implementation strictly follows the TDD approach outlined in the brief. All three test cases were written first and verified to fail before implementation, ensuring proper test-driven development practices. The Docker configuration correctly enforces the architectural constraint that Ollama remains a host service rather than a containerized dependency, which allows flexibility in deployment scenarios. The YAML structure precisely matches the test expectations, including the critical `extra_hosts` configuration for host.docker.internal routing. All prior tests remain green, confirming backward compatibility and no regression in the codebase. The implementation is minimal and focused, avoiding unnecessary complexity while meeting all specified requirements.

## Commit Hash
`2764e3f` — feat: Docker packaging for api+ui, Ollama stays on host

## Files Created/Modified
- **Created**: `Dockerfile.api` — API service container configuration
- **Created**: `Dockerfile.ui` — UI service container configuration
- **Created**: `docker-compose.yml` — Orchestration for api+ui services
- **Created**: `tests/test_docker_compose.py` — Docker composition tests
