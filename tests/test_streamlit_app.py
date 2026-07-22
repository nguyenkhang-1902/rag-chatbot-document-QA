from unittest.mock import patch
from streamlit.testing.v1 import AppTest


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_chat_flow_renders_answer_and_sources():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    fake_response = FakeResponse({"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]})
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Chính sách nghỉ phép là gì?").run()

    last_message = at.chat_message[-1].markdown[0].value
    assert "12 ngày/năm." in last_message
    assert "hr/leave.md" in last_message
