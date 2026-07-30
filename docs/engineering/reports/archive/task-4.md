# Task 4: `chain.py` — LangChain LCEL retrieval chain + `answer()`

## Brief

### Task 4: `chain.py` — LangChain LCEL retrieval chain + `answer()`

**Files:**
- Create: `app/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Consumes: `get_vectorstore` (từ `app/vectorstore.py`), `settings` (từ `app/config.py`).
- Produces: `format_docs(docs: list[Document]) -> str`, `get_llm() -> ChatOllama`, `build_chain(retriever, llm) -> Runnable` (trả về dict `{"context": list[Document], "question": str, "answer": str}` khi `.invoke(question: str)`), `answer(question: str) -> dict {"answer": str, "sources": list[str]}`. Dùng bởi `app/api.py` (Task 5).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_chain.py
from langchain_core.runnables import RunnableLambda
from langchain_community.llms.fake import FakeListLLM
from langchain_core.documents import Document

from app.chain import format_docs, build_chain, answer

def test_format_docs_includes_source_prefix():
    docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    result = format_docs(docs)
    assert "[hr/leave.md]" in result
    assert "12 ngày/năm" in result

def test_build_chain_returns_answer_and_context():
    fake_docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    fake_retriever = RunnableLambda(lambda q: fake_docs)
    fake_llm = FakeListLLM(responses=["Nhân viên được nghỉ 12 ngày/năm."])

    chain = build_chain(fake_retriever, fake_llm)
    result = chain.invoke("Chính sách nghỉ phép là gì?")

    assert result["answer"] == "Nhân viên được nghỉ 12 ngày/năm."
    assert result["context"] == fake_docs

def test_answer_returns_sorted_unique_sources(monkeypatch):
    fake_docs = [
        Document(page_content="a", metadata={"source": "hr/leave.md"}),
        Document(page_content="b", metadata={"source": "hr/leave.md"}),
        Document(page_content="c", metadata={"source": "legal/nda.md"}),
    ]

    class FakeStore:
        def as_retriever(self, search_kwargs=None):
            return RunnableLambda(lambda q: fake_docs)

    monkeypatch.setattr("app.chain.get_vectorstore", lambda: FakeStore())
    monkeypatch.setattr("app.chain.get_llm", lambda: FakeListLLM(responses=["Trả lời mẫu."]))

    result = answer("câu hỏi bất kỳ")

    assert result["answer"] == "Trả lời mẫu."
    assert result["sources"] == ["hr/leave.md", "legal/nda.md"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_chain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.chain'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/chain.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

from app.config import settings
from app.vectorstore import get_vectorstore

PROMPT = ChatPromptTemplate.from_template(
    "Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu được cung cấp dưới đây. "
    "Chỉ dùng thông tin trong context, nếu không có thông tin hãy nói rõ là không tìm thấy "
    "trong tài liệu. Trả lời bằng ngôn ngữ của câu hỏi.\n\n"
    "Context:\n{context}\n\nCâu hỏi: {question}\nTrả lời:"
)

def format_docs(docs: list) -> str:
    """Ghép nội dung chunk kèm nguồn để đưa vào prompt, phục vụ trích dẫn."""
    return "\n\n".join(f"[{doc.metadata.get('source', '?')}] {doc.page_content}" for doc in docs)

def get_llm() -> ChatOllama:
    return ChatOllama(base_url=settings.ollama_base_url, model=settings.ollama_model)

def build_chain(retriever, llm):
    """LCEL chain: retrieve 1 lần, trả về {'context', 'question', 'answer'} để vừa sinh
    câu trả lời vừa lấy được nguồn trích dẫn mà không phải gọi retriever 2 lần."""
    return RunnableParallel(context=retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
        answer=(
            (lambda x: {"context": format_docs(x["context"]), "question": x["question"]})
            | PROMPT
            | llm
            | StrOutputParser()
        )
    )

def answer(question: str) -> dict:
    """Trả lời + danh sách nguồn trích dẫn duy nhất, đã sắp xếp. Dùng cho FastAPI /chat."""
    store = get_vectorstore()
    retriever = store.as_retriever(search_kwargs={"k": settings.retriever_top_k})
    chain = build_chain(retriever, get_llm())
    result = chain.invoke(question)
    sources = sorted({doc.metadata.get("source", "?") for doc in result["context"]})
    return {"answer": result["answer"], "sources": sources}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_chain.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add app/chain.py tests/test_chain.py
git commit -m "feat: LCEL retrieval chain with single-pass citation"
```

## Global Constraints

- `RAGService`/chain không được gọi retriever 2 lần cho 1 câu hỏi (đã thiết kế qua `RunnableParallel` + `RunnablePassthrough.assign`, giữ nguyên pattern này, đừng đổi sang gọi retriever riêng rồi build_chain riêng).
- Giữ toàn bộ test cũ (Task 1-3, 10 test) xanh cùng lúc.

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 3 commit trước, đừng re-init. Dùng `python3 -m pytest`.
- Cần cài nếu chưa có: `pip install langchain-ollama`. KHÔNG cần Ollama server chạy thật — test dùng `FakeListLLM` từ `langchain_community.llms.fake` (đã cài từ Task 3).
- Report (Write tool, đường dẫn Windows, chỉ ghi file không chạy code):
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\task-4-report.md`
  Gồm: việc đã làm, output pytest thật, trạng thái cài đặt, **đoạn review tự đánh giá 4-8 câu** (đặc biệt: chain có gọi retriever đúng 1 lần không? pattern RunnableParallel+assign có rõ ràng không?), commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.

## Report

# Task 4 Report: LCEL Retrieval Chain Implementation

## Summary
Successfully implemented `app/chain.py` with LangChain Expression Language (LCEL) retrieval chain and related utility functions. All 13 tests pass (10 from Tasks 1-3 plus 3 new Task 4 tests).

## Implementation Details

### Files Created
- `app/chain.py` - LCEL chain implementation with single-pass document retrieval
- `tests/test_chain.py` - 3 new test cases for chain functionality

### Functions Implemented

1. **`format_docs(docs: list) -> str`** - Formats document chunks with source citations in `[source] content` format for prompt injection
2. **`get_llm() -> ChatOllama`** - Returns configured LLM instance from settings
3. **`build_chain(retriever, llm) -> Runnable`** - Builds LCEL chain that:
   - Takes a question string as input
   - Calls retriever once via `RunnableParallel(context=retriever, question=RunnablePassthrough())`
   - Stores both context (Document list) and question
   - Uses `RunnablePassthrough.assign()` to add answer field
   - Returns dict with `{"context": list[Document], "question": str, "answer": str}`
4. **`answer(question: str) -> dict`** - User-facing function that:
   - Creates vectorstore retriever with configured `retriever_top_k` (default 4)
   - Invokes chain with question
   - Extracts and returns sorted unique sources from retrieved documents

### Dependencies Installed
- `langchain-ollama` - for ChatOllama integration
- `httpx[socks]` - required proxy dependency for ollama client

## Test Results

```
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.1.1, pluggy-1.6.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /tmp/rag-chatbot-simple
configfile: pyproject.toml
testpaths: tests
plugins: langsmith-0.10.9, anyio-4.14.2
collecting ... collected 13 items

tests/test_chain.py::test_format_docs_includes_source_prefix PASSED      [  7%]
tests/test_chain.py::test_build_chain_returns_answer_and_context PASSED  [ 15%]
tests/test_chain.py::test_answer_returns_sorted_unique_sources PASSED    [ 23%]
tests/test_config.py::test_settings_defaults PASSED                      [ 30%]
tests/test_config.py::test_settings_env_override PASSED                  [ 38%]
tests/test_ingest.py::test_loader_registry_has_md_docx_pdf PASSED        [ 46%]
tests/test_ingest.py::test_load_documents_reads_markdown_and_tags_source PASSED [ 53%]
tests/test_ingest.py::test_load_documents_reads_docx PASSED              [ 61%]
tests/test_ingest.py::test_load_documents_skips_unsupported_extension PASSED [ 69%]
tests/test_ingest.py::test_split_documents_splits_long_text_and_keeps_metadata PASSED [ 76%]
tests/test_ingest.py::test_ingest_reports_files_and_chunks PASSED        [ 84%]
tests/test_vectorstore.py::test_get_embeddings_uses_configured_model_name PASSED [ 92%]
tests/test_vectorstore.py::test_get_vectorstore_add_and_search_roundtrip PASSED [100%]

======================== 13 passed, 1 warning in 1.60s =========================
```

## Self-Review

The implementation correctly achieves the single-pass retriever constraint through LCEL's compositional design. The chain uses `RunnableParallel(context=retriever, question=RunnablePassthrough())` to invoke the retriever exactly once at invocation time, capturing both the retrieved documents and the original question in parallel branches. This design avoids a common anti-pattern of calling the retriever separately to get context and then invoking the chain again. The `RunnablePassthrough.assign()` pattern then adds the LLM-generated answer to the parallel output without re-invoking any upstream components. The chain's return signature `{"context": list[Document], "question": str, "answer": str}` makes the retriever invocation transparent to callers, allowing the `answer()` function to extract source citations directly from the Document list without additional retriever calls. This single-pass design reduces latency and ensures answer and context always correspond to the same retrieval operation.

## Commit
- Hash: `adda22c`
- Message: `feat: LCEL retrieval chain with single-pass citation`
- Files: `app/chain.py` (83 lines), `tests/test_chain.py` (55 lines)

## Next Steps
Task 5 will wire this chain into FastAPI endpoints in `app/api.py`.
