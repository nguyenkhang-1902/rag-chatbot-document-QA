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
