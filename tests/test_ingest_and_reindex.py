import urllib.error

import pytest

from scripts import ingest_and_reindex


class _FakeResponse:
    status = 200

    def read(self):
        return b'{"status": "reindexed"}'

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_call_reindex_posts_to_admin_url(monkeypatch):
    captured = {}

    def _fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        return _FakeResponse()

    monkeypatch.setattr(ingest_and_reindex.urllib.request, "urlopen", _fake_urlopen)

    ingest_and_reindex._call_reindex("http://localhost:8000")

    assert captured["url"] == "http://localhost:8000/admin/reindex"
    assert captured["method"] == "POST"

def test_call_reindex_attaches_admin_api_key_header_when_configured(monkeypatch):
    captured = {}

    def _fake_urlopen(request, timeout):
        captured["headers"] = dict(request.header_items())
        return _FakeResponse()

    monkeypatch.setattr(ingest_and_reindex.settings, "admin_api_key", "s3cret")
    monkeypatch.setattr(ingest_and_reindex.urllib.request, "urlopen", _fake_urlopen)

    ingest_and_reindex._call_reindex("http://localhost:8000")

    assert captured["headers"]["X-admin-api-key"] == "s3cret"

def test_call_reindex_omits_header_when_admin_api_key_not_set(monkeypatch):
    captured = {}

    def _fake_urlopen(request, timeout):
        captured["headers"] = dict(request.header_items())
        return _FakeResponse()

    monkeypatch.setattr(ingest_and_reindex.settings, "admin_api_key", None)
    monkeypatch.setattr(ingest_and_reindex.urllib.request, "urlopen", _fake_urlopen)

    ingest_and_reindex._call_reindex("http://localhost:8000")

    assert "X-admin-api-key" not in captured["headers"]

def test_call_reindex_strips_trailing_slash_from_admin_url(monkeypatch):
    captured = {}

    def _fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        return _FakeResponse()

    monkeypatch.setattr(ingest_and_reindex.urllib.request, "urlopen", _fake_urlopen)

    ingest_and_reindex._call_reindex("http://localhost:8000/")

    assert captured["url"] == "http://localhost:8000/admin/reindex"

def test_main_exits_nonzero_when_reindex_call_fails(monkeypatch, capsys):
    fake_report = {
        "files_loaded": 0, "files_new": 0, "files_updated": 0,
        "chunks_indexed": 0, "files_failed": 0, "dead_letter_count": 0,
    }
    monkeypatch.setattr(ingest_and_reindex, "ingest", lambda root_dir, force: fake_report)
    monkeypatch.setattr(
        ingest_and_reindex, "_call_reindex",
        lambda admin_url: (_ for _ in ()).throw(urllib.error.URLError("connection refused")),
    )
    monkeypatch.setattr("sys.argv", ["ingest_and_reindex.py", "data/raw"])

    with pytest.raises(SystemExit) as exc_info:
        ingest_and_reindex.main()

    assert exc_info.value.code == 1
    assert "CANH BAO" in capsys.readouterr().err
