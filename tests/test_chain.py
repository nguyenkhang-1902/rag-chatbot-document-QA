from unittest.mock import patch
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

def test_get_llm_passes_num_ctx():
    from app.chain import get_llm
    with patch("app.chain.ChatOllama") as MockChatOllama:
        get_llm()
        MockChatOllama.assert_called_once_with(
            base_url="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            num_ctx=4096,
        )
