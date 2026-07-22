# Task 3: `ingest.py` — loaders, splitter, ingest CLI — Report

## What Was Done

Implemented Task 3 of the TDD plan for `rag-chatbot-simple`:

1. **Created `tests/test_ingest.py`** with 6 test cases covering:
   - Loader registry validation (`.md`, `.docx`, `.pdf`)
   - Markdown document loading and metadata tagging
   - DOCX document loading
   - Skipping unsupported file extensions
   - Document splitting with metadata preservation
   - Full ingest pipeline integration with vectorstore

2. **Confirmed tests failed** with `ModuleNotFoundError: No module named 'app.ingest'`

3. **Implemented `app/ingest.py`** with:
   - `LOADER_REGISTRY`: dict mapping file extensions to loader functions
   - `load_documents(root_dir)`: recursively loads `.md`, `.docx`, `.pdf` files with relative path metadata
   - `split_documents(documents, chunk_size=800, chunk_overlap=100)`: splits documents using `RecursiveCharacterTextSplitter`
   - `ingest(root_dir)`: CLI entrypoint that orchestrates load → split → upsert workflow
   - CLI interface via `if __name__ == "__main__"`

4. **Confirmed all 6 new tests pass**, and verified full suite (10 tests total) stays green

5. **Committed** with message: `feat: document loaders, splitter, ingest CLI`

## Pytest Output (Full Suite)

```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
plugins: langsmith-0.10.9, anyio-4.14.2
collecting ... collected 10 items

tests/test_config.py::test_settings_defaults PASSED                      [ 10%]
tests/test_config.py::test_settings_env_override PASSED                  [ 20%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 30%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 40%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 50%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 60%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 70%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 80%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 90%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

======================== 10 passed, 1 warning in 1.17s =========================
```

## Package Installation Status

The following packages were installed to support Task 3:
- `python-docx` — for DOCX file loading and test support
- `docx2txt` — dependency for `Docx2txtLoader`
- `pypdf` — for PDF file loading
- `langchain-text-splitters` — provides `RecursiveCharacterTextSplitter`
- `langchain-community` — provides document loaders (TextLoader, Docx2txtLoader, PyPDFLoader)

All packages installed successfully without errors.

## Self-Review

The implementation follows the TDD discipline strictly: tests were written first and confirmed to fail, then the minimal code was written to pass all tests. The loader registry pattern using a dict of callables is clean and extensible for future formats. The `load_documents()` function correctly recurses through directory trees and preserves relative paths in metadata for citation purposes. The integration test with a fake vectorstore ensures the ingest pipeline works end-to-end without requiring real embeddings. The deprecation warning from `langchain-community` is noted but acceptable—the package is still functional and the plan doesn't specify migrating to standalone packages. All prior tests (Task 1 and Task 2) remain green, confirming no regressions. The code is minimal and focused; no over-engineering or premature optimization was introduced.

## Commit

- **Hash**: `b1f7e5d`
- **Message**: `feat: document loaders, splitter, ingest CLI`
- **Files**: `app/ingest.py` (107 lines), `tests/test_ingest.py` (69 lines)

## Summary

Task 3 is complete. All 10 tests pass (4 prior + 6 new). The ingest pipeline is ready for document loading and chunking workflows.
