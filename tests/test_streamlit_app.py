from unittest.mock import patch
from urllib.parse import quote

from streamlit.testing.v1 import AppTest


class FakeStreamResponse:
    """Gia lap requests.Response o che do stream=True: khong co .json(),
    chi co .headers (doc X-Sources) va .iter_content() tra ve tung chunk
    text - dung cho endpoint /chat/stream (khac /chat cu tra JSON 1 lan)."""

    def __init__(self, chunks, headers=None):
        self._chunks = chunks
        self.headers = headers or {}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=None, decode_unicode=False):
        return iter(self._chunks)


def test_chat_flow_streams_answer_and_renders_sources_from_header():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    fake_response = FakeStreamResponse(
        ["12 ", "ngày", "/năm."], headers={"X-Sources": "hr/leave.md"}
    )
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Chính sách nghỉ phép là gì?").run()

    # markdown[-1]: placeholder duoc ghi de nhieu lan trong luc stream, chi
    # gia tri CUOI CUNG (sau khi ghep het chunk + xoa con tro nhap nhay) moi
    # la noi dung thuc su hien thi.
    last_message = at.chat_message[-1].markdown[-1].value
    assert "12 ngày/năm." in last_message
    assert "hr/leave.md" in last_message
    assert "▌" not in last_message  # con tro nhap nhay phai duoc xoa o ban ghi cuoi


def test_chat_flow_shows_no_sources_when_header_empty():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    fake_response = FakeStreamResponse(["Không tìm thấy trong tài liệu."], headers={"X-Sources": ""})
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Câu hỏi ngoài phạm vi tài liệu?").run()

    last_message = at.chat_message[-1].markdown[-1].value
    assert "không có" in last_message


def test_chat_flow_decodes_vietnamese_source_names():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    header = ",".join(quote(n) for n in ["Nghị định 1.md", "Lương, thưởng.md"])
    fake_response = FakeStreamResponse(["Trả lời."], headers={"X-Sources": header})
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Câu hỏi bất kỳ?").run()

    assert "*Nguồn: Nghị định 1.md, Lương, thưởng.md*" in at.chat_message[-1].markdown[-1].value
