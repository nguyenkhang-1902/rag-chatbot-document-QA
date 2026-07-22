# Task 2 Report: `vectorstore.py` — Embedding + Chroma Vectorstore Wiring

## Work Completed

Following the TDD workflow specified in the brief, I:

1. **Created failing tests** (`tests/test_vectorstore.py`):
   - `test_get_embeddings_uses_configured_model_name`: Verifies that `get_embeddings()` calls `HuggingFaceEmbeddings` with the configured model name from settings.
   - `test_get_vectorstore_add_and_search_roundtrip`: Tests that the vectorstore can add texts with metadata and retrieve them via similarity search using a `FakeEmbeddings` mock to avoid loading the real BGE-m3 model during testing.

2. **Confirmed test failures** (expected `ModuleNotFoundError: No module named 'app.vectorstore'`)

3. **Implemented the module** (`app/vectorstore.py`):
   - `get_embeddings()` → Returns `HuggingFaceEmbeddings` configured with `settings.embedding_model` (defaults to "BAAI/bge-m3")
   - `get_vectorstore(embeddings=None)` → Returns `Chroma` instance with persistence at `settings.chroma_path`, using the provided embeddings or calling `get_embeddings()` if not provided

4. **Installed required dependencies**:
   - `langchain-huggingface` v1.2.2
   - `langchain-chroma` v1.1.0
   - `chromadb` v1.5.9 (pulled in by langchain-chroma)
   - Multiple transitive dependencies (huggingface-hub, langchain-core, tokenizers, etc.)

5. **Verified all tests pass** (4/4 tests: 2 from Task 1 config tests + 2 new vectorstore tests)

6. **Committed changes** with exact message: `feat: embedding and Chroma vectorstore wiring`

## Pytest Output

```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
plugins: langsmith-0.10.9, anyio-4.14.2
collecting ... collected 4 items

tests/test_config.py::test_settings_defaults PASSED                      [ 25%]
tests/test_config.py::test_settings_env_override PASSED                  [ 50%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 75%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

============================== 4 passed in 0.97s ===============================
```

## Package Installation Status

All required packages installed successfully via `pip install langchain-huggingface langchain-chroma`. The ecosystem includes:
- Core LangChain stack (langchain-core, langchain-huggingface, langchain-chroma, langchain-protocol, langsmith)
- Embedding provider: HuggingFace Hub + tokenizers
- Vector DB: ChromaDB with full dependency stack (grpcio, uvicorn, opentelemetry, kubernetes, aiohttp, etc.)
- No version conflicts; all dependencies resolved cleanly.

## Self-Review

The implementation matches the brief exactly: two functions with correct signatures, using `settings.embedding_model` and `settings.chroma_path` from the Task 1 config, and both consuming/producing the specified interfaces. The `FakeEmbeddings` mock in tests avoids expensive model downloads during CI. The persistent Chroma store at `settings.chroma_path` is correctly configured for Task 3's ingest and Task 4's retriever. One minor design consideration: the `get_vectorstore()` optional embedding parameter is implemented as `embeddings or get_embeddings()`, which is pragmatic for testing but means embeddings are lazily instantiated only if explicitly passed; this allows Task 3 and Task 4 to optionally share a single embeddings instance if they call `get_embeddings()` once. No deviations from the brief were made. All git operations succeeded without issues in the `/tmp` Linux sandbox. Risk mitigation: Task 3 (ingest) and Task 4 (chain) will now have access to these stable interfaces.

## Commit Hash

`5034a35`
