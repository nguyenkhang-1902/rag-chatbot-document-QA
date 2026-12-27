import os
import sqlite3

import pytest

from scripts import backup_chroma


def _make_fake_chroma_dir(root) -> str:
    """Tao 1 thu muc gia mo phong cau truc Chroma persist that:
    chroma.sqlite3 (co du lieu) + 1 thu muc con UUID chua file .bin."""
    source_dir = str(root / "chroma_db")
    os.makedirs(source_dir)

    conn = sqlite3.connect(os.path.join(source_dir, backup_chroma.SQLITE_FILENAME))
    conn.execute("CREATE TABLE collections (id TEXT, name TEXT)")
    conn.execute("INSERT INTO collections VALUES ('abc', 'documents')")
    conn.commit()
    conn.close()

    collection_dir = os.path.join(source_dir, "7d6ad3d8-uuid")
    os.makedirs(collection_dir)
    with open(os.path.join(collection_dir, "data_level0.bin"), "wb") as f:
        f.write(b"\x00\x01\x02binary-segment-data")

    return source_dir


def test_backup_once_copies_sqlite_data_and_binary_segment_files(tmp_path):
    source_dir = _make_fake_chroma_dir(tmp_path)
    dest_root = str(tmp_path / "backups")

    dest_dir = backup_chroma.backup_once(source_dir, dest_root)

    assert os.path.isdir(dest_dir)
    conn = sqlite3.connect(os.path.join(dest_dir, "chroma.sqlite3"))
    rows = conn.execute("SELECT id, name FROM collections").fetchall()
    conn.close()
    assert rows == [("abc", "documents")]

    with open(os.path.join(dest_dir, "7d6ad3d8-uuid", "data_level0.bin"), "rb") as f:
        assert f.read() == b"\x00\x01\x02binary-segment-data"

def test_backup_once_raises_when_source_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        backup_chroma.backup_once(str(tmp_path / "khong-ton-tai"), str(tmp_path / "backups"))

def test_backup_once_names_dest_dir_by_timestamp(tmp_path, monkeypatch):
    source_dir = _make_fake_chroma_dir(tmp_path)
    monkeypatch.setattr(backup_chroma.time, "strftime", lambda fmt: "20260921_090000")

    dest_dir = backup_chroma.backup_once(source_dir, str(tmp_path / "backups"))

    assert os.path.basename(dest_dir) == "chroma_20260921_090000"

def _make_backup_dirs(dest_root, names) -> None:
    os.makedirs(dest_root, exist_ok=True)
    for name in names:
        os.makedirs(os.path.join(dest_root, name))

def test_prune_old_backups_keeps_only_most_recent_n(tmp_path):
    dest_root = str(tmp_path / "backups")
    _make_backup_dirs(
        dest_root,
        ["chroma_20260101_000000", "chroma_20260102_000000", "chroma_20260103_000000"],
    )

    removed = backup_chroma._prune_old_backups(dest_root, keep=2)

    remaining = sorted(os.listdir(dest_root))
    assert remaining == ["chroma_20260102_000000", "chroma_20260103_000000"]
    assert len(removed) == 1 and removed[0].endswith("chroma_20260101_000000")

def test_prune_old_backups_disabled_when_keep_not_positive(tmp_path):
    dest_root = str(tmp_path / "backups")
    _make_backup_dirs(dest_root, ["chroma_20260101_000000", "chroma_20260102_000000"])

    removed = backup_chroma._prune_old_backups(dest_root, keep=0)

    assert removed == []
    assert sorted(os.listdir(dest_root)) == ["chroma_20260101_000000", "chroma_20260102_000000"]

def test_prune_old_backups_ignores_entries_without_chroma_prefix(tmp_path):
    dest_root = str(tmp_path / "backups")
    _make_backup_dirs(dest_root, ["chroma_20260101_000000", "README.md_leftover"])

    removed = backup_chroma._prune_old_backups(dest_root, keep=0)

    assert removed == []
    assert set(os.listdir(dest_root)) == {"chroma_20260101_000000", "README.md_leftover"}

def test_prune_old_backups_noop_when_dest_root_missing(tmp_path):
    removed = backup_chroma._prune_old_backups(str(tmp_path / "khong-ton-tai"), keep=5)
    assert removed == []
