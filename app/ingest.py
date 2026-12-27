import hashlib
import json
import os
import shutil
import sys

from langchain_community.document_loaders import TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.dedup import append_dedup_log, find_exact_duplicates, find_semantic_duplicates
from app.dir_mismatch import append_department_flags, find_department_mismatches
from app.ingestion_log import append_ingestion_log_entry, build_log_entry, check_coverage
from app.injection_guard import append_injection_flags, find_injection_flags
from app.metadata_schema import build_metadata
from app.pii_guard import append_pii_flags, find_pii_flags
from app.text_cleaner import detect_boilerplate_lines, normalize_whitespace, strip_boilerplate
from app.title_mismatch import append_title_mismatch_flags, find_title_content_mismatches
from app.vectorstore import get_vectorstore

def _load_md(path: str):
    return TextLoader(path, encoding="utf-8").load()

def _load_docx(path: str):
    return Docx2txtLoader(path).load()

LOADER_REGISTRY = {".md": _load_md, ".docx": _load_docx}

def load_documents(root_dir: str) -> list:
    """Đọc đệ quy mọi file .md/.docx trong root_dir, gắn đầy đủ schema
    metadata bắt buộc (source, department, subpath, updated_at, ingested_at
    - xem app.metadata_schema, Case 02/05) cho mỗi Document."""
    documents = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            ext = os.path.splitext(filename)[1].lower()
            loader_fn = LOADER_REGISTRY.get(ext)
            if loader_fn is None:
                continue
            file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(file_path, root_dir).replace(os.sep, "/")
            file_metadata = build_metadata(rel_path, file_path)
            for doc in loader_fn(file_path):
                doc.metadata.update(file_metadata)
                documents.append(doc)
    return documents

def split_documents(documents: list, chunk_size: int = 800, chunk_overlap: int = 100) -> list:
    """Chia document thành chunk chồng lấn, giữ nguyên metadata (source) cho mỗi chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)

def _file_hash(path: str) -> str:
    """SHA-256 nội dung file - dùng để phát hiện file có thật sự đổi nội dung
    hay không (khác mtime: mtime đổi khi copy/touch dù nội dung y hệt)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()

def _scan_supported_files(root_dir: str) -> dict:
    """Quét đệ quy root_dir, trả về {rel_path: (file_path, ext)} cho mọi file
    có loader hỗ trợ (.md/.docx)."""
    found = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in LOADER_REGISTRY:
                continue
            file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(file_path, root_dir).replace(os.sep, "/")
            found[rel_path] = (file_path, ext)
    return found

def _load_manifest(manifest_path: str) -> dict:
    """Doc manifest chinh - neu file chinh hong (JSON loi, vd ghi bi ngat
    giua chung truoc khi co atomic write ben duoi), fallback doc ban
    `.bak` thay vi coi nhu mat trang (buoc toan bo re-ingest lai tu dau)."""
    if not os.path.isfile(manifest_path):
        return {}
    try:
        with open(manifest_path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        backup_path = manifest_path + ".bak"
        if os.path.isfile(backup_path):
            with open(backup_path, encoding="utf-8") as f:
                return json.load(f)
        raise

def _save_manifest(manifest_path: str, manifest: dict) -> None:
    """Ghi atomic (file tam + os.replace) de tien trinh bi ngat giua chung
    (crash/kill/mat dien) khong lam hong file manifest chinh - os.replace()
    la thao tac doi ten, khong the "nua voi". Giu them ban `.bak` cua noi
    dung TRUOC do lam luoi an toan thu 2 cho _load_manifest()."""
    parent = os.path.dirname(manifest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.isfile(manifest_path):
        shutil.copyfile(manifest_path, manifest_path + ".bak")
    tmp_path = manifest_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, manifest_path)

def _load_json(path: str, default):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default

def _save_json(path: str, data) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# So lan loi PARSE lien tiep (khong tinh loi tam thoi nhu file dang bi
# khoa) truoc khi 1 file bi chuyen sang dead-letter va ngung tu dong thu
# lai o cac lan ingest sau.
DEAD_LETTER_THRESHOLD = 3

def _delete_chunks_for_source(store, rel_path: str) -> int:
    """Xoá toàn bộ chunk trong Chroma ứng với 1 rel_path (source metadata).
    Trả về số chunk đã xoá."""
    existing = store.get(where={"source": rel_path})
    ids = existing.get("ids") or []
    if ids:
        store.delete(ids=ids)
    return len(ids)

def ingest(
    root_dir: str,
    manifest_path: str | None = None,
    force: bool = False,
    dedup_log_path: str | None = None,
    dept_flag_path: str | None = None,
    title_flag_path: str | None = None,
    injection_flag_path: str | None = None,
    pii_flag_path: str | None = None,
    ingestion_log_path: str | None = None,
    fail_count_path: str | None = None,
    dead_letter_path: str | None = None,
    known_boilerplate_path: str | None = None,
) -> dict:
    """CLI entrypoint: chỉ (re)load file MỚI hoặc ĐÃ ĐỔI nội dung (so hash
    SHA-256 với lần ingest trước, lưu trong manifest_path) - file không đổi
    thì bỏ qua, không đọc/embed lại. File đã đổi thì xoá chunk cũ (theo
    metadata source) trước khi ingest bản mới, tránh chunk cũ còn sót lại
    lẫn với chunk mới.

    force=True: bỏ qua manifest, coi mọi file là mới - dùng khi cần rebuild
    lại toàn bộ index (vd đổi chunk_size/embedding model).

    Sau khi split thành chunk, loại bỏ chunk trùng (2 tầng) trước khi embed:
    (1) trùng 100% nội dung (hash) với 1 chunk đã có từ source khác, (2)
    trùng ngữ nghĩa (diễn đạt lại, chữ khác nhưng cosine similarity giữa
    embedding > 0.97) - tầng 2 dùng lại chính embedding phải tính để ingest,
    không gọi LLM. Cả 2 tầng đều xử lý TỰ ĐỘNG (không chỉ flag cho người
    review) vì đây là quyết định chắc chắn, không có vùng xám như Case
    3/11. Log các chunk bị loại vào dedup_log_path (mặc định
    "<root_dir>/.dedup_log.json").

    Sau khi load xong tài liệu mới/đổi, so department suy từ nội dung
    (app.dept_classifier, dựa trên bộ từ khoá, không dùng LLM) với
    department suy từ thư mục cha (path) - lệch thì CẢNH BÁO (soft gate,
    KHÔNG chặn ingest, KHÔNG tự re-route file) và ghi vào dept_flag_path
    (mặc định "<root_dir>/.dept_mismatch_flags.json") để người dùng xem
    lại, dùng chung nguyên tắc "hash không đổi thì không cảnh báo lại" đã
    chốt ở case 03.

    Tương tự, so tiêu đề H1 của mỗi file với chính nội dung thân bài của nó
    (app.title_mismatch, cũng bộ từ khoá thuần, không LLM) - bắt được cả
    trường hợp tên/tiêu đề đúng department nhưng sai TOPIC bên trong (case
    dept_classifier không bắt được vì cùng department). Cũng soft gate,
    ghi vào title_flag_path (mặc định "<root_dir>/.title_mismatch_flags.json").

    Trước các bước trên, mỗi Document được: (a) gắn schema metadata bắt
    buộc suy từ filesystem - source/department/subpath/updated_at/
    ingested_at (app.metadata_schema, Case 02 + Case 05 - subpath tách
    riêng khỏi department để không vỡ khi thư mục lồng sâu hơn 1 cấp);
    (b) rule-based clean nội dung - chuẩn hoá whitespace + xoá các dòng
    boilerplate lặp lại giống hệt nhau ở nhiều file khác nhau trong đợt
    ingest (app.text_cleaner, Case 01).

    File nào load lỗi (corrupt, parse error) KHÔNG làm crash cả đợt ingest
    - được bắt riêng, ghi vào "failures" của ingestion log
    (ingestion_log_path, mặc định "<root_dir>/.ingestion_log.jsonl", JSONL -
    mỗi dòng 1 lần chạy ingest) và KHÔNG được đánh dấu vào manifest, để lần
    ingest sau tự động thử lại. Mỗi lần chạy cũng ghi kèm coverage check
    (app.ingestion_log.check_coverage) - so toàn bộ file thực tế trên đĩa
    (kể cả định dạng không hỗ trợ) với manifest, tránh "không tự biết
    thiếu" khi 1 file bị bỏ sót âm thầm.

    Quyết định thiết kế: xem docs/engineering/reports/case-studies/
    case-04-volume-lon.md (2026-07-23) - incremental ingest là hạ tầng
    chung, không riêng 1 case (dùng chung với case-09-du-lieu-cu.md).
    Dedup: xem case-08-trung-lap.md. Department mismatch: xem
    case-03-sai-thu-muc.md. Title/content mismatch: xem
    case-10-filename-content-khong-khop.md. Rác/boilerplate: xem
    case-01-du-lieu-rac.md. Metadata schema: xem case-02-thieu-metadata.md,
    case-05-thu-muc-long-sau.md. Ingestion log/coverage: xem
    case-07-tai-lieu-thieu-sai-loi.md."""
    manifest_path = manifest_path or os.path.join(root_dir, ".ingest_manifest.json")
    dedup_log_path = dedup_log_path or os.path.join(root_dir, ".dedup_log.json")
    dept_flag_path = dept_flag_path or os.path.join(root_dir, ".dept_mismatch_flags.json")
    title_flag_path = title_flag_path or os.path.join(root_dir, ".title_mismatch_flags.json")
    injection_flag_path = injection_flag_path or os.path.join(root_dir, ".injection_flags.json")
    pii_flag_path = pii_flag_path or os.path.join(root_dir, ".pii_flags.json")
    ingestion_log_path = ingestion_log_path or os.path.join(root_dir, ".ingestion_log.jsonl")
    fail_count_path = fail_count_path or os.path.join(root_dir, ".ingest_fail_counts.json")
    dead_letter_path = dead_letter_path or os.path.join(root_dir, ".ingest_dead_letter.json")
    known_boilerplate_path = known_boilerplate_path or os.path.join(root_dir, ".known_boilerplate.json")
    manifest = {} if force else _load_manifest(manifest_path)
    fail_counts: dict = {} if force else _load_json(fail_count_path, {})
    dead_letter: dict = {} if force else _load_json(dead_letter_path, {})
    current_files = _scan_supported_files(root_dir)

    hashes = {rel_path: _file_hash(file_path) for rel_path, (file_path, _ext) in current_files.items()}
    # File da vao dead-letter (loi PARSE lien tiep vuot DEAD_LETTER_THRESHOLD
    # o cac dot ingest truoc) bi loai khoi to_process ngay tu day - khong
    # con tu dong thu lai vo thoi han, can nguoi xem file dead_letter_path
    # va can thiep thu cong (sua file roi xoa entry, hoac ingest force=True).
    new_paths = [p for p in current_files if p not in manifest and p not in dead_letter]
    changed_paths = [
        p for p in current_files
        if p in manifest and manifest[p].get("hash") != hashes[p] and p not in dead_letter
    ]
    unchanged_paths = [p for p in current_files if p not in new_paths and p not in changed_paths]
    removed_paths = [p for p in manifest if p not in current_files]
    to_process = new_paths + changed_paths

    store = get_vectorstore()

    # Xoa chunk CU cua file da doi/xoa duoc doi xuong PHIA DUOI (sau khi da
    # them xong chunk MOI), khong con xoa NGAY tai day nhu truoc - xem giai
    # thich chi tiet o khoi code phia sau ("Xoa SAU khi da them...").
    documents = []
    failures = []
    for rel_path in to_process:
        file_path, ext = current_files[rel_path]
        loader_fn = LOADER_REGISTRY[ext]
        try:
            loaded_docs = loader_fn(file_path)
            file_metadata = build_metadata(rel_path, file_path)
        except (PermissionError, OSError) as exc:
            # Loi TAM THOI (vd file dang bi khoa boi ung dung khac luc
            # ingest chay) - khong tinh vao fail-count/dead-letter, tu dong
            # thu lai binh thuong o lan ingest ke tiep.
            failures.append({"path": rel_path, "error": f"{type(exc).__name__}: {exc}"})
            continue
        except Exception as exc:  # noqa: BLE001 - co y bat moi loi parse, khong de crash ca dot ingest
            # Loi PARSE that (nhieu kha nang vinh vien) - tang fail-count
            # LIEN TIEP, vuot DEAD_LETTER_THRESHOLD thi chuyen sang
            # dead-letter va ngung tu dong thu lai (xem loc o new_paths/
            # changed_paths phia tren).
            failures.append({"path": rel_path, "error": f"{type(exc).__name__}: {exc}"})
            fail_counts[rel_path] = fail_counts.get(rel_path, 0) + 1
            if fail_counts[rel_path] >= DEAD_LETTER_THRESHOLD:
                dead_letter[rel_path] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "fail_count": fail_counts.pop(rel_path),
                }
            continue
        fail_counts.pop(rel_path, None)  # thanh cong -> reset dem loi lien tiep
        for doc in loaded_docs:
            doc.metadata.update(file_metadata)
            documents.append(doc)
    failed_paths = {f["path"] for f in failures}

    # Case 01: rule-based cleaning - normalize whitespace + xoa boilerplate
    # (dong lap lai giong het nhau o nhieu file KHAC NHAU trong dot ingest
    # nay, vd footer/disclaimer). Detect tren toan bo van ban da gop theo
    # source, roi ap dung xoa cho TUNG Document rieng le (giu nguyen cau
    # truc nhieu Document/1 source, vd PDF nhieu trang).
    known_boilerplate = set(_load_json(known_boilerplate_path, []))

    raw_text_by_source: dict[str, str] = {}
    for doc in documents:
        source = doc.metadata.get("source")
        raw_text_by_source[source] = raw_text_by_source.get(source, "") + "\n" + doc.page_content
    normalized_by_source = {s: normalize_whitespace(t) for s, t in raw_text_by_source.items()}
    # Xoa truoc cac dong DA XAC NHAN la boilerplate tu cac dot ingest truoc
    # (tich luy trong known_boilerplate_path) - detect_boilerplate_lines()
    # can nhieu file CUNG dot moi tu phat hien duoc, nen ingest le te vai
    # file/lan gan nhu vo dung neu khong co buoc nay.
    if known_boilerplate:
        normalized_by_source = {
            s: normalize_whitespace(strip_boilerplate(t, known_boilerplate))
            for s, t in normalized_by_source.items()
        }
    new_boilerplate_lines = detect_boilerplate_lines(normalized_by_source)
    boilerplate_lines = known_boilerplate | new_boilerplate_lines
    for doc in documents:
        doc.page_content = normalize_whitespace(strip_boilerplate(doc.page_content, boilerplate_lines))
    if new_boilerplate_lines - known_boilerplate:
        _save_json(known_boilerplate_path, sorted(boilerplate_lines))

    text_by_source: dict[str, str] = {}
    for doc in documents:
        source = doc.metadata.get("source")
        text_by_source[source] = text_by_source.get(source, "") + "\n" + doc.page_content
    dept_mismatches = find_department_mismatches(text_by_source)
    if dept_mismatches:
        append_department_flags(dept_mismatches, dept_flag_path)

    title_mismatches = find_title_content_mismatches(text_by_source)
    if title_mismatches:
        append_title_mismatch_flags(title_mismatches, title_flag_path)

    # Rui ro bao mat (xem risk-assessment-report.md muc 4, truoc day CHUA
    # xu ly): quet tai lieu MOI/DOI luc ingest de flag som, thay vi de tin
    # hieu chi lo ra luc retrieve/generate that. Ca 2 chi FLAG (soft gate),
    # khong tu dong chan - cung nguyen tac voi dept/title mismatch o tren.
    injection_flags = find_injection_flags(text_by_source)
    if injection_flags:
        append_injection_flags(injection_flags, injection_flag_path)

    pii_flags = find_pii_flags(text_by_source)
    if pii_flags:
        append_pii_flags(pii_flags, pii_flag_path)

    chunks = split_documents(documents)
    chunks, exact_dup_records = find_exact_duplicates(store, chunks)
    chunks, semantic_dup_records = find_semantic_duplicates(store, chunks, store.embeddings)
    duplicate_records = exact_dup_records + semantic_dup_records
    if duplicate_records:
        append_dedup_log(duplicate_records, dedup_log_path)
    if chunks:
        # Chroma tu choi metadata value la None (vd department=None cho file
        # o root, hop le theo app/metadata_schema.py) - bo cac key None
        # truoc khi ghi, giu nguyen y nghia "khong co field nay" thay vi
        # "field = None".
        for chunk in chunks:
            chunk.metadata = {k: v for k, v in chunk.metadata.items() if v is not None}
        # store.add_documents() ghi thang xuong Chroma._collection.upsert() ma
        # khong tu chia batch (khac update_documents() cua cung thu vien) - corpus
        # lon (vd benchmark Zalo ~2.000 van ban) sinh ra so chunk vuot qua gioi han
        # SQLite backend (max_batch_size, vd 5461) neu ghi 1 lan, nen phai tu chia.
        max_batch_size = store._collection._client.get_max_batch_size()
        for i in range(0, len(chunks), max_batch_size):
            store.add_documents(chunks[i : i + max_batch_size])
        # BM25 corpus (app/chain.py, dung cho hybrid search) cache toan bo
        # chunk tai thoi diem build - phai bao invalidate sau khi them
        # chunk moi, neu khong query tiep theo van dung index CU (thieu
        # chunk vua ingest o nhanh BM25, du nhanh dense van thay binh
        # thuong vi Chroma tu cap nhat). Import cuc bo (khong o dau file)
        # de tranh import app.chain (va ca chuoi langchain_ollama) khi chi
        # can chay ingest thuan tuy, khong dinh khoi dong ca chatbot.
        from app.chain import refresh_bm25_corpus

        refresh_bm25_corpus()

    # Xoa chunk CU cua file da doi/xoa SAU KHI da them xong chunk MOI (dao
    # nguoc thu tu so voi truoc day - truoc day xoa cu NGAY o dau ham, TRUOC
    # khi load/dedup/embed xong, tao ra 1 khoang thoi gian (dai bang ca thoi
    # gian xu ly dot ingest nay) ma store KHONG CO chunk nao cua file do -
    # user hoi dung luc do se khong tim thay tai lieu o CA 2 ban, du ban cu
    # van con dung). Them-truoc-xoa-sau AN TOAN voi dedup: find_exact_
    # duplicates()/find_semantic_duplicates() (app/dedup.py) da CHU DONG
    # loai tru so sanh CUNG source (existing_sources.discard(source), filter
    # source $ne khi query store) - nen chunk MOI khong bi nham la "trung
    # lap voi chinh ban CU cua no" trong khoang thoi gian ca 2 ban cung ton
    # tai. Doi lai: co 1 khoang ngan CA 2 ban (cu + moi) cung xuat hien
    # trong ket qua retrieval - chap nhan duoc, tot hon la khong tim thay gi.
    #
    # Rieng file trong failed_paths (doi nhung load lai LOI - vd .docx bi
    # hong khi luu lai): KHONG xoa chunk cu - giu nguyen de con tra loi
    # duoc trong luc cho fix, dung nguyen tac voi manifest ben duoi (khong
    # danh dau file loi, lan ingest sau tu dong thu lai).
    for rel_path in changed_paths + removed_paths:
        if rel_path in failed_paths:
            continue
        _delete_chunks_for_source(store, rel_path)

    if to_process or removed_paths:
        # Semantic cache (app/chain.py) khong tu biet noi dung nguon vua
        # doi - phai chu dong xoa sau MOI lan ingest co thay doi that (file
        # moi/doi/xoa), tranh tra loi cache CU sai noi dung cho cau hoi
        # tuong duong hoi sau khi du lieu da cap nhat. Import cuc bo, cung
        # ly do voi refresh_bm25_corpus() o tren.
        from app.chain import clear_semantic_cache

        clear_semantic_cache()

    for rel_path in to_process:
        if rel_path in failed_paths:
            continue  # khong danh dau vao manifest - lan ingest sau tu dong thu lai
        manifest[rel_path] = {"hash": hashes[rel_path]}
    for rel_path in removed_paths:
        del manifest[rel_path]
    _save_manifest(manifest_path, manifest)
    _save_json(fail_count_path, fail_counts)
    _save_json(dead_letter_path, dead_letter)

    coverage = check_coverage(root_dir, manifest, LOADER_REGISTRY)

    report = {
        "files_loaded": len(to_process) - len(failures),
        "chunks_indexed": len(chunks),
        "files_new": len(new_paths),
        "files_updated": len(changed_paths),
        "files_skipped_unchanged": len(unchanged_paths),
        "files_removed": len(removed_paths),
        "chunks_deduplicated": len(duplicate_records),
        "dept_mismatches_flagged": len(dept_mismatches),
        "title_mismatches_flagged": len(title_mismatches),
        "injection_flags": len(injection_flags),
        "pii_flags": len(pii_flags),
        "boilerplate_lines_removed": len(boilerplate_lines),
        "files_failed": len(failures),
        "dead_letter_count": len(dead_letter),
        "unsupported_format_files": len(coverage["unsupported_format"]),
    }
    append_ingestion_log_entry(build_log_entry(report, failures), ingestion_log_path)
    return report

if __name__ == "__main__":
    # Console Windows mac dinh dung codepage cp1252 (khong stdout.encoding
    # UTF-8 nhu tren Linux/Mac) - crash ngay khi print() gap dau tieng Viet
    # (vd "Đã") du terminal/redirect co ho tro UTF-8 that hay khong.
    sys.stdout.reconfigure(encoding="utf-8")
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    force = "--force" in sys.argv[2:]
    report = ingest(root, force=force)
    print(
        f"Đã load {report['files_loaded']} tài liệu "
        f"(mới: {report['files_new']}, đổi: {report['files_updated']}, "
        f"bỏ qua vì không đổi: {report['files_skipped_unchanged']}, "
        f"đã xoá vì không còn file: {report['files_removed']}), "
        f"index {report['chunks_indexed']} chunk vào Chroma "
        f"(bỏ qua {report['chunks_deduplicated']} chunk trùng lặp nội dung, "
        f"cảnh báo {report['dept_mismatches_flagged']} file có thể sai thư mục, "
        f"cảnh báo {report['title_mismatches_flagged']} file tiêu đề không khớp nội dung, "
        f"cảnh báo {report['injection_flags']} file có dấu hiệu prompt injection, "
        f"cảnh báo {report['pii_flags']} file có thể chứa PII, "
        f"lỗi parse {report['files_failed']} file, "
        f"{report['dead_letter_count']} file đã vào dead-letter (cần can thiệp thủ công), "
        f"{report['unsupported_format_files']} file định dạng không hỗ trợ)."
    )
