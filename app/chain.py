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
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
    )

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
