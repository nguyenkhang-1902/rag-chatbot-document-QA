"""
Stress test: kiem tra pipeline app/ingest.py::ingest() khong vo (crash,
cham bat thuong, memory) o quy mo 10k+ tai lieu - phuc vu cau hoi "du an
RAG that su o quy mo toi thieu bao nhieu tai lieu".

Sinh N tai lieu tong hop (noi dung bien the tu template gan voi tu vung
that cua tung department, phan bo deu 4 phong ban, cay san 1 ti le nho
ban sao y het de test dedup o quy mo lon) vao thu muc tam, chay ingest()
THAT (dung FakeEmbeddings SHA-256-based - khong can tai BAAI/bge-m3, model
qua nang de chay trong sandbox nay) va bao cao thoi gian + so lieu.

QUAN TRONG - day la stress test CO CHE/LOGIC (manifest JSON o quy mo lon,
hash 10k+ file, chunking, dedup 2 tang, dept/title classifier), KHONG PHAI
benchmark chat luong semantic that (can embedding that, xem
scripts/quality_fixtures/eval_large_doc_recall.py - chay tren may co
Ollama/BGE-m3 that).

Chay: python scripts/quality_fixtures/stress_test_scale.py [N]
(mac dinh N=12000 neu khong truyen tham so)
"""
import hashlib
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_chroma import Chroma

import app.ingest as ingest_module
from app.ingest import ingest

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
# WORK_DIR chi chua corpus .md - KHONG duoc dat chroma_db/manifest/flag file
# ben trong day, vi ingest() quet toan bo root_dir de tinh coverage/unsupported
# format - file nhi phan cua Chroma (chroma.sqlite3, *.bin) se bi dem nham la
# "unsupported_format_files" (phat hien khi debug: 5-6 file lech du lieu that
# khong doi theo N, luon = so file noi bo cua Chroma/flag json). Moi thu phu
# (chroma_db, dept/title flag json) dat o thu muc chi em rieng.
WORK_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_stress_test_tmp", "corpus")
SIDE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_stress_test_tmp", "side")

DEPARTMENTS = ["hr", "finance", "legal", "engineering"]

TEMPLATES = {
    "hr": [
        "Chính sách nghỉ phép áp dụng cho nhân viên mục {n}: nghỉ phép năm 12 ngày, đăng ký qua phòng nhân sự trước {days} ngày làm việc, quản lý trực tiếp phê duyệt.",
        "Quy trình onboarding nhân viên mới số {n}: buddy hướng dẫn tuần đầu hòa nhập, quản lý trực tiếp đánh giá sau {days} ngày thử việc.",
        "Phụ cấp thâm niên áp dụng từ mốc {n} năm làm việc, chi trả kèm phiếu lương hàng tháng, thưởng chuyên cần tính riêng.",
    ],
    "finance": [
        "Quy định chứng từ thanh toán mục {n}: hoá đơn hợp lệ phải nộp trong vòng {days} ngày làm việc kể từ khi phát sinh chi phí, quyết toán qua phòng kế toán.",
        "Định mức công tác phí mục {n}: phụ cấp lưu trú theo khu vực, tạm ứng trước chuyến công tác {days} ngày, ban giám đốc phê duyệt.",
        "Kiểm kê tài sản định kỳ mục {n}: lập biên bản chênh lệch, quyết toán tài sản trong {days} ngày cuối năm tài chính.",
    ],
    "legal": [
        "Điều {n}. Quy định về thời giờ làm việc: người lao động là người được nghỉ ít nhất {days} giờ liên tục mỗi tuần theo quy định.",
        "Điều {n}. Phạm vi điều chỉnh liên quan mục {n}: áp dụng cho quan hệ lao động trong phạm vi {days} ngày kể từ ngày ký, giải thích từ ngữ tại khoản sau.",
        "Điều {n}. Đối tượng áp dụng: người sử dụng lao động là tổ chức có thuê mướn lao động theo quy định tại khoản {n}, thông qua ngày quy định riêng.",
    ],
    "engineering": [
        "Quy định code review mục {n}: reviewer phản hồi merge request trong vòng {days} giờ theo SLO, maintainer phụ trách backend frontend.",
        "SLO cho pull request số {n}: codebase chính có ít nhất 2 maintainer, thời gian phản hồi reviewer tối đa {days} giờ.",
        "Quy trình cho kỹ sư mục {n}: maintainer duyệt merge request, edge case cần unblock trong {days} giờ làm việc.",
    ],
}


def generate_corpus(n: int) -> None:
    root = os.path.dirname(WORK_DIR)  # _stress_test_tmp/ - xoa sach ca corpus+side
    if os.path.isdir(root):
        shutil.rmtree(root, ignore_errors=True)
    os.makedirs(SIDE_DIR, exist_ok=True)
    for dept in DEPARTMENTS:
        os.makedirs(os.path.join(WORK_DIR, dept), exist_ok=True)

    per_dept = max(1, n // len(DEPARTMENTS))
    duplicate_every = 50  # ~2% file la ban sao y het file truoc 10 vi tri - test dedup quy mo lon

    for dept in DEPARTMENTS:
        templates = TEMPLATES[dept]
        for i in range(per_dept):
            dest = os.path.join(WORK_DIR, dept, f"{dept}-{i:05d}.md")
            if duplicate_every and i > 10 and i % duplicate_every == 0:
                src_path = os.path.join(WORK_DIR, dept, f"{dept}-{i - 10:05d}.md")
                content = open(src_path, encoding="utf-8").read()
            else:
                template = random.choice(templates)
                body = template.format(n=i, days=random.randint(1, 30))
                # Tieu de lay tu chinh cau dau cua than bai (thay vi tieu
                # de boilerplate rieng) - tranh false-positive title-
                # mismatch hang loat do tieu de/than bai khong chung tu
                # vung (loi da gap khi thu N=200 lan dau).
                title_snippet = body.split(":")[0].split(".")[0]
                content = f"# {title_snippet} (tài liệu {dept} số {i})\n\n" + body
            with open(dest, "w", encoding="utf-8") as f:
                f.write(content)


class _StressFakeEmbeddings:
    """Fake embedding SHA-256-based, dung 8 chieu VA can giua ve 0
    (byte/128.0 - 1.0, cho gia tri am/duong deu co) thay vi 0..255 thuan
    duong. Ly do: vector toan gia tri DUONG (nhu ban dau) khien MOI cap
    vector deu nam cung 1 "octant", lam cosine similarity trung binh cao
    bat thuong (phat hien khi chay stress test N=200 lan dau, 183/200 file
    bi coi la trung lap - qua cao bat thuong, la loi gia lap chu khong
    phai tin hieu that). Can giua + tang so chieu giam han bias nay."""

    DIMS = 8

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    @classmethod
    def _vec(cls, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [(digest[i] / 128.0) - 1.0 for i in range(cls.DIMS)]


def main():
    print(f"Sinh {N} tai lieu tong hop vao {WORK_DIR} ...")
    t0 = time.time()
    generate_corpus(N)
    gen_time = time.time() - t0
    print(f"  xong trong {gen_time:.1f}s")

    chroma_dir = os.path.join(SIDE_DIR, "_chroma_db")
    store_holder = {}

    def fake_get_vectorstore():
        if "store" not in store_holder:
            store_holder["store"] = Chroma(
                collection_name="stress",
                embedding_function=_StressFakeEmbeddings(),
                persist_directory=chroma_dir,
            )
        return store_holder["store"]

    ingest_module.get_vectorstore = fake_get_vectorstore

    print("Chay ingest() lan 1 (toan bo file moi)...")
    t0 = time.time()
    report1 = ingest(WORK_DIR)
    t1 = time.time() - t0
    print(f"  xong trong {t1:.1f}s ({report1['files_loaded'] / t1:.1f} file/s)")
    print("  report:", json.dumps(report1, ensure_ascii=False, indent=2))

    print("Chay ingest() lan 2 (khong doi gi - phai skip toan bo)...")
    t0 = time.time()
    report2 = ingest(WORK_DIR)
    t2 = time.time() - t0
    print(f"  xong trong {t2:.2f}s")
    print("  report:", json.dumps(report2, ensure_ascii=False, indent=2))

    assert report2["files_loaded"] == 0, "Lan chay 2 phai skip toan bo, khong doc lai file nao"

    manifest_path = os.path.join(WORK_DIR, ".ingest_manifest.json")
    manifest_size_kb = os.path.getsize(manifest_path) / 1024

    print("\n=== TONG KET ===")
    print(f"So tai lieu: {N}")
    print(f"Thoi gian sinh corpus: {gen_time:.1f}s")
    print(f"Thoi gian ingest lan 1 (toan bo moi): {t1:.1f}s ({N / t1:.1f} file/s)")
    print(f"Thoi gian ingest lan 2 (incremental, 0 file doi): {t2:.2f}s")
    print(f"Kich thuoc manifest JSON: {manifest_size_kb:.1f} KB")
    print(f"Chunk trung lap loai bo (exact+semantic): {report1['chunks_deduplicated']}")
    print(f"File dept-mismatch flagged: {report1['dept_mismatches_flagged']}")
    print(f"File title-mismatch flagged: {report1['title_mismatches_flagged']}")
    print(f"File loi parse: {report1['files_failed']}")

    shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
