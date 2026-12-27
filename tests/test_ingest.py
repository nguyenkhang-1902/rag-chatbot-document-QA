import hashlib
import json
import os

import docx
from langchain_core.documents import Document
from langchain_chroma import Chroma

import app.ingest as ingest_module
from app.ingest import LOADER_REGISTRY, _load_manifest, _save_manifest, load_documents, split_documents, ingest

def test_loader_registry_has_md_docx():
    assert set(LOADER_REGISTRY.keys()) == {".md", ".docx"}

def test_load_documents_reads_markdown_and_tags_source(tmp_path):
    (tmp_path / "leave.md").write_text("# Nghỉ phép\n12 ngày/năm.", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert len(docs) == 1
    assert "12 ngày/năm" in docs[0].page_content
    assert docs[0].metadata["source"] == "leave.md"

def test_load_documents_reads_docx(tmp_path):
    d = docx.Document()
    d.add_paragraph("Chính sách lương: trả vào ngày 5 hàng tháng.")
    d.save(str(tmp_path / "pay.docx"))
    docs = load_documents(str(tmp_path))
    assert any("trả vào ngày 5" in doc.page_content for doc in docs)

def test_load_documents_skips_unsupported_extension(tmp_path):
    (tmp_path / "notes.txt").write_text("not supported", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert docs == []

def test_split_documents_splits_long_text_and_keeps_metadata():
    long_doc = Document(page_content="câu. " * 500, metadata={"source": "x.md"})
    chunks = split_documents([long_doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "x.md" for chunk in chunks)

class _FakeEmbeddings:
    """Vector gia dua tren SHA-256 (3 byte dau -> 0..255 moi chieu) thay vi
    len(text) % 5 (cu) - ban dau chi co 5 gia tri rieng biet nen cosine
    similarity giua 2 VAN BAN KHAC NHAU thuong tinh co ra >0.97 mot cach
    ngau nhien (vd len%5=1 va len%5=2 da cho cosine ~0.994), khien tang
    semantic-dedup (Case 8) loai nham chunk khong lien quan. SHA-256 cho
    do phan tan rong hon nhieu (256^3 to hop), van xac dinh/deterministic."""
    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]
    def embed_query(self, text):
        return self._vec(text)
    @staticmethod
    def _vec(text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(digest[0]), float(digest[1]), float(digest[2])]

def test_ingest_reports_files_and_chunks(tmp_path, monkeypatch):
    (tmp_path / "leave.md").write_text("Nghỉ phép 12 ngày mỗi năm.", encoding="utf-8")

    fake_store = Chroma(
        collection_name="test",
        embedding_function=_FakeEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    monkeypatch.setattr("app.ingest.get_vectorstore", lambda: fake_store)

    report = ingest(str(tmp_path))

    assert report["files_loaded"] == 1
    assert report["chunks_indexed"] >= 1

def _setup_incremental_env(tmp_path, monkeypatch):
    """Data dir tach khoi chroma dir - giong that hon (chroma_db khong nam
    trong data/raw). Tra ve (data_dir, manifest_path, store)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    fake_store = Chroma(
        collection_name="test",
        embedding_function=_FakeEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    monkeypatch.setattr("app.ingest.get_vectorstore", lambda: fake_store)
    return data_dir, str(tmp_path / "manifest.json"), fake_store

def test_ingest_skips_unchanged_files_on_second_run(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Chinh sach A: nghi phep 12 ngay.", encoding="utf-8")
    (data_dir / "b.md").write_text("Chinh sach B: luong tra ngay 5.", encoding="utf-8")

    r1 = ingest(str(data_dir), manifest_path=manifest_path)
    assert r1["files_new"] == 2 and r1["files_skipped_unchanged"] == 0

    r2 = ingest(str(data_dir), manifest_path=manifest_path)
    assert r2["files_new"] == 0
    assert r2["files_updated"] == 0
    assert r2["files_skipped_unchanged"] == 2
    assert r2["files_loaded"] == 0  # khong doc lai file nao ca

def test_ingest_replaces_chunks_when_file_content_changes(tmp_path, monkeypatch):
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Chinh sach A ban 1: nghi phep 12 ngay.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)

    (data_dir / "a.md").write_text("Chinh sach A ban 2: nghi phep 15 ngay.", encoding="utf-8")
    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["files_updated"] == 1
    remaining = store.get(where={"source": "a.md"})
    assert all("ban 2" in doc for doc in remaining["documents"])
    assert not any("ban 1" in doc for doc in remaining["documents"])

def test_ingest_removes_chunks_when_file_deleted_from_disk(tmp_path, monkeypatch):
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Chinh sach A.", encoding="utf-8")
    (data_dir / "b.md").write_text("Chinh sach B.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)

    (data_dir / "b.md").unlink()
    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["files_removed"] == 1
    assert store.get(where={"source": "b.md"})["ids"] == []

def test_ingest_force_reingest_ignores_manifest(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Chinh sach A.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)

    report = ingest(str(data_dir), manifest_path=manifest_path, force=True)
    assert report["files_new"] == 1  # force -> coi nhu moi, khong tinh la "khong doi"

def test_ingest_flags_department_mismatch_without_blocking_ingest(tmp_path, monkeypatch):
    """Case 3: file dat sai thu muc (noi dung legal nhung nam trong hr/)
    van duoc ingest binh thuong (soft gate, KHONG chan) nhung phai duoc
    flag vao dept_flag_path."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    hr_dir = data_dir / "hr"
    hr_dir.mkdir()
    (hr_dir / "dung.md").write_text(
        "Checklist onboarding: phòng nhân sự chào mừng nhân viên mới, phân công buddy hòa nhập.",
        encoding="utf-8",
    )
    (hr_dir / "sai.md").write_text(
        "Quốc hội thông qua ngày 20/11/2019. Trong Bộ luật này, người lao động là người làm việc "
        "cho người sử dụng lao động là tổ chức. Phạm vi điều chỉnh, đối tượng áp dụng, "
        "giải thích từ ngữ được quy định chi tiết.",
        encoding="utf-8",
    )
    dept_flag_path = str(tmp_path / "dept_flags.json")

    report = ingest(str(data_dir), manifest_path=manifest_path, dept_flag_path=dept_flag_path)

    assert report["dept_mismatches_flagged"] == 1
    assert store.get(where={"source": "hr/sai.md"})["ids"] != []  # van duoc ingest, khong bi chan

    with open(dept_flag_path, encoding="utf-8") as f:
        flags = json.load(f)
    assert len(flags) == 1
    assert flags[0]["path"] == "hr/sai.md"
    assert flags[0]["content_department"] == "legal"

def test_ingest_flags_title_content_mismatch_without_blocking_ingest(tmp_path, monkeypatch):
    """Case 10: tieu de dung nhung than bai la chu de khac hoan toan van
    duoc ingest binh thuong (soft gate) nhung phai duoc flag."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "sai-tieu-de.md").write_text(
        "# Chính sách nghỉ phép năm\n\n"
        "Code review là bắt buộc đối với mọi merge request. Reviewer và maintainer "
        "phụ trách backend, frontend theo quy trình SLO đã thống nhất trong codebase.",
        encoding="utf-8",
    )
    title_flag_path = str(tmp_path / "title_flags.json")

    report = ingest(str(data_dir), manifest_path=manifest_path, title_flag_path=title_flag_path)

    assert report["title_mismatches_flagged"] == 1
    assert store.get(where={"source": "sai-tieu-de.md"})["ids"] != []  # van duoc ingest

    with open(title_flag_path, encoding="utf-8") as f:
        flags = json.load(f)
    assert len(flags) == 1
    assert flags[0]["path"] == "sai-tieu-de.md"

def test_ingest_tags_chunks_with_full_metadata_schema_including_nested_subpath(tmp_path, monkeypatch):
    """Case 2 + Case 5: chunk sau ingest phai co du schema metadata bat
    buoc, va voi file nam trong thu muc long sau (hr/policies/2026/),
    department van phai la 'hr' (chi segment dau), subpath gom nguyen phan
    con lai - khong vo khi cau truc thu muc sau hon 1 cap."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    nested_dir = data_dir / "hr" / "policies" / "2026"
    nested_dir.mkdir(parents=True)
    (nested_dir / "chinh-sach.md").write_text("Chính sách nghỉ phép chi tiết.", encoding="utf-8")

    ingest(str(data_dir), manifest_path=manifest_path)

    result = store.get(where={"source": "hr/policies/2026/chinh-sach.md"})
    assert len(result["ids"]) >= 1
    metadata = result["metadatas"][0]
    assert metadata["department"] == "hr"
    assert metadata["subpath"] == "policies/2026/chinh-sach.md"
    assert metadata["updated_at"]
    assert metadata["ingested_at"]

def test_ingest_strips_boilerplate_lines_repeated_across_files(tmp_path, monkeypatch):
    """Case 1: dong lap lai giong het nhau o nhieu file trong cung dot
    ingest (vd footer/disclaimer) phai bi xoa khoi noi dung duoc embed."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    footer = "© 2026 Công ty ABC. Mọi quyền được bảo lưu."
    for i in range(4):
        (data_dir / f"doc{i}.md").write_text(
            f"Nội dung riêng biệt số {i} khá dài để không bị dedup nhầm.\n{footer}",
            encoding="utf-8",
        )

    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["boilerplate_lines_removed"] >= 1
    all_docs = store.get()
    assert not any(footer in doc for doc in all_docs["documents"])

def test_ingest_survives_one_corrupt_file_and_still_ingests_the_rest(tmp_path, monkeypatch):
    """Case 7: 1 file .docx gia (khong phai zip hop le, Docx2txtLoader se
    nem exception) khong duoc lam crash ca dot ingest - cac file con lai
    van phai duoc ingest binh thuong, va file loi duoc ghi vao failures,
    KHONG duoc danh dau vao manifest (de retry lan sau)."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "good.md").write_text("Nội dung hợp lệ.", encoding="utf-8")
    (data_dir / "bad.docx").write_bytes(b"khong phai file docx hop le, chi la text thuong")

    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["files_failed"] == 1
    assert store.get(where={"source": "good.md"})["ids"] != []

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    assert "bad.docx" not in manifest
    assert "good.md" in manifest

def test_ingest_writes_ingestion_log_entry_per_run(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Nội dung A.", encoding="utf-8")
    log_path = str(tmp_path / "ingestion_log.jsonl")

    ingest(str(data_dir), manifest_path=manifest_path, ingestion_log_path=log_path)
    ingest(str(data_dir), manifest_path=manifest_path, ingestion_log_path=log_path)  # chay lan 2

    with open(log_path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 2  # moi lan chay 1 dong, khong ghi de

def test_ingest_reports_unsupported_format_files_via_coverage(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Nội dung A.", encoding="utf-8")
    (data_dir / "notes.txt").write_text("Định dạng không hỗ trợ.", encoding="utf-8")

    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["unsupported_format_files"] == 1

def test_ingest_deduplicates_exact_same_content_across_files(tmp_path, monkeypatch):
    """Case 8: 2 file khac ten nhung noi dung giong het nhau - chunk trung
    phai bi loai truoc khi embed, chi con 1 ban duy nhat trong Chroma."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    same_text = "Chinh sach nghi phep: 12 ngay moi nam, khong cong don."
    (data_dir / "a.md").write_text(same_text, encoding="utf-8")
    (data_dir / "a_copy.md").write_text(same_text, encoding="utf-8")

    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["chunks_deduplicated"] == 1
    all_docs = store.get()
    assert len(all_docs["ids"]) == 1  # chi 1 chunk duoc embed, khong phai 2

def test_ingest_keeps_old_chunks_when_changed_file_fails_to_reparse(tmp_path, monkeypatch):
    """Fix rang buoc concurrent-ingest: neu 1 file DA ingest thanh cong bi
    sua (hash doi) nhung ban MOI load lai LOI (vd .docx bi hong khi luu),
    khong duoc xoa mat chunk CU. Truoc fix: ingest() xoa chunk cu NGAY luc
    biet file 'doi' (hash khac), TRUOC khi biet load lai co thanh cong hay
    khong - file loi mat sach noi dung cho toi khi fix va ingest lai thanh
    cong. Sau fix: chi xoa chunk cu SAU khi chunk moi da them thanh cong,
    va bo qua xoa hoan toan voi file nam trong failed_paths."""
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    d = docx.Document()
    d.add_paragraph("Chính sách A bản đầu còn đúng.")
    a_path = data_dir / "a.docx"
    d.save(str(a_path))
    ingest(str(data_dir), manifest_path=manifest_path)
    assert store.get(where={"source": "a.docx"})["ids"] != []

    a_path.write_bytes(b"khong con la file docx hop le nua")  # hash doi, load se loi
    report = ingest(str(data_dir), manifest_path=manifest_path)

    assert report["files_failed"] == 1
    assert store.get(where={"source": "a.docx"})["ids"] != []  # van con chunk CU, khong bi xoa mat

def test_ingest_clears_semantic_cache_after_content_change(tmp_path, monkeypatch):
    """Semantic cache (app/chain.py) khong tu biet noi dung nguon vua doi -
    ingest() phai chu dong goi clear_semantic_cache() sau khi co thay doi
    that (file moi/doi/xoa), tranh cau hoi tuong duong an cache SAI sau khi
    du lieu da cap nhat."""
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Nội dung A.", encoding="utf-8")

    calls = {"n": 0}
    monkeypatch.setattr(
        "app.chain.clear_semantic_cache", lambda: calls.__setitem__("n", calls["n"] + 1)
    )

    ingest(str(data_dir), manifest_path=manifest_path)

    assert calls["n"] == 1

def test_ingest_does_not_clear_semantic_cache_when_nothing_changed(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Nội dung A.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)  # lan 1: co thay doi that

    calls = {"n": 0}
    monkeypatch.setattr(
        "app.chain.clear_semantic_cache", lambda: calls.__setitem__("n", calls["n"] + 1)
    )
    ingest(str(data_dir), manifest_path=manifest_path)  # lan 2: khong gi doi (skip unchanged)

    assert calls["n"] == 0

# --- Quick win 1: manifest ghi atomic + backup (2026-09-18) ---

def test_save_manifest_writes_atomically_and_keeps_backup_of_previous_version(tmp_path):
    manifest_path = str(tmp_path / "manifest.json")

    _save_manifest(manifest_path, {"a.md": {"hash": "v1"}})
    assert not os.path.isfile(manifest_path + ".tmp")  # file tam khong con sot lai
    assert not os.path.isfile(manifest_path + ".bak")  # chua co ban truoc do de backup

    _save_manifest(manifest_path, {"a.md": {"hash": "v2"}})
    assert _load_manifest(manifest_path) == {"a.md": {"hash": "v2"}}
    with open(manifest_path + ".bak", encoding="utf-8") as f:
        assert json.load(f) == {"a.md": {"hash": "v1"}}  # .bak la ban NGAY TRUOC lan ghi nay

def test_load_manifest_falls_back_to_backup_when_main_file_is_corrupt(tmp_path):
    manifest_path = str(tmp_path / "manifest.json")
    _save_manifest(manifest_path, {"a.md": {"hash": "v1"}})
    _save_manifest(manifest_path, {"a.md": {"hash": "v2"}})  # tao .bak = {"hash": "v1"}

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("{ghi bi ngat giua chung, khong phai JSON hop le")

    assert _load_manifest(manifest_path) == {"a.md": {"hash": "v1"}}

def test_ingest_creates_manifest_backup_after_second_run(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "a.md").write_text("Nội dung A.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)
    assert not os.path.isfile(manifest_path + ".bak")

    (data_dir / "b.md").write_text("Nội dung B.", encoding="utf-8")
    ingest(str(data_dir), manifest_path=manifest_path)
    assert os.path.isfile(manifest_path + ".bak")

# --- Quick win 2: dead-letter + phan biet loi tam thoi/vinh vien (2026-09-18) ---

def test_ingest_moves_permanently_failing_file_to_dead_letter_after_threshold(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "bad.docx").write_bytes(b"khong phai file docx hop le")
    dead_letter_path = str(tmp_path / "dead_letter.json")

    report = None
    for _ in range(3):  # == DEAD_LETTER_THRESHOLD
        report = ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path)
        assert report["files_failed"] == 1
    assert report["dead_letter_count"] == 1

    report = ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path)
    assert report["files_failed"] == 0  # khong con tu dong thu lai nua
    assert report["dead_letter_count"] == 1

    with open(dead_letter_path, encoding="utf-8") as f:
        dead_letter = json.load(f)
    assert "bad.docx" in dead_letter

def test_ingest_temporary_error_does_not_count_toward_dead_letter(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    (data_dir / "locked.docx").write_bytes(b"placeholder")
    dead_letter_path = str(tmp_path / "dead_letter.json")

    def _raise_permission_error(_path):
        raise PermissionError("file dang duoc mo boi ung dung khac")

    monkeypatch.setitem(ingest_module.LOADER_REGISTRY, ".docx", _raise_permission_error)

    report = None
    for _ in range(5):  # nhieu hon DEAD_LETTER_THRESHOLD nhung la loi TAM THOI
        report = ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path)
        assert report["files_failed"] == 1

    assert report["dead_letter_count"] == 0

def test_ingest_resets_fail_count_after_file_is_fixed(tmp_path, monkeypatch):
    data_dir, manifest_path, _store = _setup_incremental_env(tmp_path, monkeypatch)
    bad_path = data_dir / "flaky.docx"
    bad_path.write_bytes(b"chua phai file docx hop le")
    dead_letter_path = str(tmp_path / "dead_letter.json")
    fail_count_path = str(tmp_path / "fail_counts.json")

    ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path, fail_count_path=fail_count_path)
    ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path, fail_count_path=fail_count_path)
    with open(fail_count_path, encoding="utf-8") as f:
        assert json.load(f)["flaky.docx"] == 2  # gan nguong 3 nhung chua toi

    d = docx.Document()
    d.add_paragraph("Nội dung hợp lệ sau khi fix.")
    d.save(str(bad_path))
    report = ingest(str(data_dir), manifest_path=manifest_path, dead_letter_path=dead_letter_path, fail_count_path=fail_count_path)
    assert report["files_failed"] == 0

    with open(fail_count_path, encoding="utf-8") as f:
        assert "flaky.docx" not in json.load(f)

# --- Quick win 3: thu vien boilerplate tich luy qua nhieu lan ingest (2026-09-18) ---

def test_ingest_strips_previously_known_boilerplate_even_with_a_single_new_file(tmp_path, monkeypatch):
    data_dir, manifest_path, store = _setup_incremental_env(tmp_path, monkeypatch)
    footer = "© 2026 Công ty ABC. Mọi quyền được bảo lưu."
    known_boilerplate_path = str(tmp_path / "known_boilerplate.json")
    for i in range(4):
        (data_dir / f"doc{i}.md").write_text(
            f"Nội dung riêng biệt số {i} khá dài để không bị dedup nhầm.\n{footer}",
            encoding="utf-8",
        )
    ingest(str(data_dir), manifest_path=manifest_path, known_boilerplate_path=known_boilerplate_path)
    with open(known_boilerplate_path, encoding="utf-8") as f:
        assert footer in json.load(f)

    # Dot sau chi co 1 file MOI - khong du so luong de detect_boilerplate_lines()
    # tu phat hien lai, nhung van phai bi strip vi da nam trong thu vien known.
    (data_dir / "solo.md").write_text(
        f"Nội dung đơn lẻ hoàn toàn khác các file trước.\n{footer}",
        encoding="utf-8",
    )
    ingest(str(data_dir), manifest_path=manifest_path, known_boilerplate_path=known_boilerplate_path)

    solo_docs = store.get(where={"source": "solo.md"})
    assert not any(footer in doc for doc in solo_docs["documents"])
