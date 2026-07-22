import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Chatbot cá nhân")
st.title("RAG Chatbot cá nhân")
st.caption(
    "Chatbot trả lời dựa trên tài liệu đã ingest. Đây là project cá nhân/demo, "
    "không phải tư vấn chính thức."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Nhập câu hỏi về tài liệu của bạn...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            resp = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            sources = ", ".join(data["sources"]) if data["sources"] else "không có"
            content = f"{data['answer']}\n\n*Nguồn: {sources}*"
        except requests.RequestException as exc:
            content = f"Lỗi khi gọi API: {exc}"
        st.markdown(content)

    st.session_state.messages.append({"role": "assistant", "content": content})
