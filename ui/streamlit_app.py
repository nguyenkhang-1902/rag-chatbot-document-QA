import os
from urllib.parse import unquote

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
        placeholder = st.empty()
        # Hien chi bao NGAY luc gui cau hoi (0s delay), KHONG doi 2-3s roi
        # moi hien nhu spinner thuong thay: p50 latency THAT cua app nay da
        # la 4.5-4.8s va p95 co the toi 17s khi bat reranker (xem
        # docs/engineering/reports/technical-reports/hardware-upgrade-
        # benchmark-report.md muc 3/8.1) - khong co "duong nhanh" nao de
        # tranh nhap nhay ca, moi cau hoi deu can chi bao ngay tu dau.
        placeholder.markdown("_Đang tìm tài liệu liên quan..._")
        try:
            # Dung /chat/stream (khac /chat cu) de nguoi dung thay chu chay
            # ra dan ngay tu luc co token dau tien (TTFT, thuong 1-3s), thay
            # vi nhin man hinh dung yen suot 4.5-17s roi nhan nguyen cuc cau
            # tra loi. Sources tra ve qua HTTP header "X-Sources" (xem
            # app/api.py::chat_stream) - co san ngay, khong phai doi stream
            # xong hay goi them 1 request /chat rieng.
            resp = requests.post(
                f"{API_URL}/chat/stream",
                json={"question": question},
                stream=True,
                timeout=180,
            )
            resp.raise_for_status()
            sources_header = resp.headers.get("X-Sources", "")

            answer_parts: list[str] = []
            for chunk in resp.iter_content(chunk_size=None, decode_unicode=True):
                if not chunk:
                    continue
                answer_parts.append(chunk)
                # "▌" bao dang con sinh chu (kieu ChatGPT) - bo di o lan
                # ghi cuoi cung ben duoi.
                placeholder.markdown("".join(answer_parts) + " ▌")

            answer = "".join(answer_parts)
            sources_list = [unquote(s) for s in sources_header.split(",") if s]
            sources = ", ".join(sources_list) if sources_list else "không có"
            content = f"{answer}\n\n*Nguồn: {sources}*"
        except requests.RequestException as exc:
            content = f"Lỗi khi gọi API: {exc}"
        placeholder.markdown(content)

    st.session_state.messages.append({"role": "assistant", "content": content})
