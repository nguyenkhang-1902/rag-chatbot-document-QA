"""Case 7: kiem tra check_coverage/append_ingestion_log_entry/build_log_entry."""
import json
import os

from app.ingest import LOADER_REGISTRY
from app.ingestion_log import append_ingestion_log_entry, build_log_entry, check_coverage


def test_check_coverage_separates_covered_unsupported_and_not_yet(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "b.md").write_text("x", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")  # dinh dang khong ho tro

    manifest = {"a.md": {"hash": "dummy"}}  # b.md chua co trong manifest

    coverage = check_coverage(str(tmp_path), manifest, LOADER_REGISTRY)

    assert coverage["covered"] == ["a.md"]
    assert coverage["not_yet_ingested"] == ["b.md"]
    assert coverage["unsupported_format"] == ["notes.txt"]


def test_check_coverage_ignores_hidden_system_files(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / ".ingest_manifest.json").write_text("{}", encoding="utf-8")

    coverage = check_coverage(str(tmp_path), {"a.md": {}}, LOADER_REGISTRY)

    all_files = coverage["covered"] + coverage["unsupported_format"] + coverage["not_yet_ingested"]
    assert ".ingest_manifest.json" not in all_files


def test_build_log_entry_includes_timestamp_and_failures():
    report = {"files_loaded": 2, "files_failed": 1}
    failures = [{"path": "bad.docx", "error": "BadZipFile: File is not a zip file"}]

    entry = build_log_entry(report, failures)

    assert "timestamp" in entry
    assert entry["files_loaded"] == 2
    assert entry["failures"] == failures


def test_append_ingestion_log_entry_appends_jsonl_without_overwriting(tmp_path):
    log_path = str(tmp_path / "log.jsonl")
    append_ingestion_log_entry({"run": 1}, log_path)
    append_ingestion_log_entry({"run": 2}, log_path)

    with open(log_path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    assert len(lines) == 2
    assert lines[0]["run"] == 1
    assert lines[1]["run"] == 2
