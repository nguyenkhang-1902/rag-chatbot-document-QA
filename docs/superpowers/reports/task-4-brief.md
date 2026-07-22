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
  `D:\Project\rag-chatbot-simple\docs\superpowers\reports\task-4-report.md`
  Gồm: việc đã làm, output pytest thật, trạng thái cài đặt, **đoạn review tự đánh giá 4-8 câu** (đặc biệt: chain có gọi retriever đúng 1 lần không? pattern RunnableParallel+assign có rõ ràng không?), commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.
