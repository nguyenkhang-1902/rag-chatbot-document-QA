from unittest.mock import patch
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)

def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

def test_chat_returns_answer_and_sources():
    fake_result = {"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]}
    with patch("app.api.chain_answer", return_value=fake_result) as mock_answer:
        resp = client.post("/chat", json={"question": "Chính sách nghỉ phép?"})

    assert resp.status_code == 200
    assert resp.json() == fake_result
    mock_answer.assert_called_once_with("Chính sách nghỉ phép?")

def test_chat_rejects_missing_question():
    resp = client.post("/chat", json={})
    assert resp.status_code == 422

def test_chat_stream_returns_concatenated_chunks():
    def _fake_stream(question):
        yield "Nhân "
        yield "viên "
        yield "được nghỉ 12 ngày."

    with patch("app.api.chain_stream_answer", side_effect=_fake_stream) as mock_stream:
        resp = client.post("/chat/stream", json={"question": "Chính sách nghỉ phép?"})

    assert resp.status_code == 200
    assert resp.text == "Nhân viên được nghỉ 12 ngày."
    mock_stream.assert_called_once_with("Chính sách nghỉ phép?")

def test_admin_reindex_refreshes_bm25_and_clears_semantic_cache():
    """Endpoint goi qua HTTP tu script ingest rieng (khac tien trinh voi
    server) de bao lam moi cache - xem app/api.py::reindex."""
    with patch("app.api.refresh_bm25_corpus") as mock_refresh, patch(
        "app.api.clear_semantic_cache"
    ) as mock_clear:
        resp = client.post("/admin/reindex")

    assert resp.status_code == 200
    assert resp.json() == {"status": "reindexed"}
    mock_refresh.assert_called_once()
    mock_clear.assert_called_once()
