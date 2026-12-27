from unittest.mock import patch
from urllib.parse import unquote

from fastapi.testclient import TestClient

from app.api import app
from app.config import settings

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

def test_chat_stream_returns_concatenated_chunks_and_sources_header():
    def _fake_chunks():
        yield "Nhân "
        yield "viên "
        yield "được nghỉ 12 ngày."

    with patch(
        "app.api.prepare_stream_answer",
        return_value=(["hr/leave.md"], _fake_chunks()),
    ) as mock_prepare:
        resp = client.post("/chat/stream", json={"question": "Chính sách nghỉ phép?"})

    assert resp.status_code == 200
    assert resp.text == "Nhân viên được nghỉ 12 ngày."
    assert resp.headers["x-sources"] == "hr/leave.md"
    mock_prepare.assert_called_once_with("Chính sách nghỉ phép?")

def test_chat_stream_sources_header_joins_multiple_sources_with_comma():
    def _fake_chunks():
        yield "Trả lời."

    with patch(
        "app.api.prepare_stream_answer",
        return_value=(["a.md", "b.md"], _fake_chunks()),
    ):
        resp = client.post("/chat/stream", json={"question": "Câu hỏi bất kỳ?"})

    assert resp.headers["x-sources"] == "a.md,b.md"

def test_chat_stream_sources_header_survives_vietnamese_and_comma_names():
    """HTTP header chi nhan latin-1: ten file co dau tung lam endpoint vang
    UnicodeEncodeError. Dau phay trong ten cung khong duoc lam tach sai."""
    names = ["Nghị định 1.md", "hr/Lương, thưởng.md", "100%.md"]
    with patch(
        "app.api.prepare_stream_answer",
        return_value=(names, iter(["Trả lời."])),
    ):
        resp = client.post("/chat/stream", json={"question": "Câu hỏi bất kỳ?"})

    assert resp.status_code == 200
    assert [unquote(s) for s in resp.headers["x-sources"].split(",")] == names

def test_chat_stream_sources_header_empty_when_no_sources():
    def _fake_chunks():
        yield "Không tìm thấy trong tài liệu."

    with patch("app.api.prepare_stream_answer", return_value=([], _fake_chunks())):
        resp = client.post("/chat/stream", json={"question": "Câu hỏi bất kỳ?"})

    assert resp.headers["x-sources"] == ""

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

def test_admin_reindex_rejects_missing_key_when_auth_enabled(monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", "s3cret")
    with patch("app.api.refresh_bm25_corpus") as mock_refresh:
        resp = client.post("/admin/reindex")

    assert resp.status_code == 401
    mock_refresh.assert_not_called()

def test_admin_reindex_rejects_wrong_key_when_auth_enabled(monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", "s3cret")
    with patch("app.api.refresh_bm25_corpus") as mock_refresh:
        resp = client.post("/admin/reindex", headers={"X-Admin-Api-Key": "wrong"})

    assert resp.status_code == 401
    mock_refresh.assert_not_called()

def test_admin_reindex_accepts_correct_key_when_auth_enabled(monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", "s3cret")
    with patch("app.api.refresh_bm25_corpus") as mock_refresh, patch(
        "app.api.clear_semantic_cache"
    ) as mock_clear:
        resp = client.post("/admin/reindex", headers={"X-Admin-Api-Key": "s3cret"})

    assert resp.status_code == 200
    mock_refresh.assert_called_once()
    mock_clear.assert_called_once()
