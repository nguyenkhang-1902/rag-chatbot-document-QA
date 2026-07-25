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
