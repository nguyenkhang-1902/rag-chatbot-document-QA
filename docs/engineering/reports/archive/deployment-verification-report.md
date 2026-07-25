# Deployment & Stress-Test Report

Ngày: 2026-07-22. Phạm vi: xác minh toàn bộ pipeline chạy thật (ingest → Docker → Ollama → API →
trích dẫn nguồn) trên máy dev thật (Windows, GPU 4GB VRAM), sau khi 8 task + fix-1 đã có code xanh
qua pytest nhưng chưa từng chạy end-to-end thực tế ngoài test giả lập (fake embeddings/LLM).

## 1. Sự cố hạ tầng phát hiện và đã xử lý

| # | Sự cố | Nguyên nhân gốc | Cách xử lý |
|---|---|---|---|
| 1 | `docker compose up --build` lỗi hash mismatch khi cài `requirements-api.txt` | Gói tải về bị lỗi/mirror flaky khi build lần đầu (không liên quan code) | Build lại `--no-cache`, qua ngay |
| 2 | `.env` không có tác dụng khi chạy trong container | **Bug thật của project**: `docker-compose.yml` chưa từng có `env_file` cho service `api`, nên mọi override (`OLLAMA_MODEL`, `OLLAMA_NUM_CTX`...) bị bỏ qua, container luôn dùng default cứng trong `app/config.py` | Thêm `env_file: [{path: .env, required: false}]` cho service `api` (giữ `environment:` hardcode `OLLAMA_BASE_URL`/`CHROMA_PATH` vì `environment:` luôn override `env_file:`) — commit `997e6ba` |
| 3 | Ollama lỗi `model 'qwen2.5:7b-instruct' not found (404)` | Máy chỉ có `qwen2.5:3b-instruct` được pull sẵn, default code là 7b | Tạo `.env` set `OLLAMA_MODEL=qwen2.5:3b-instruct` (đã có sự cố #2 chặn trước khi sửa) |
| 4 | Ollama lỗi `cudaMalloc failed: out of memory` (cả GPU lẫn CPU fallback đều fail) | RAM hệ thống cạn kiệt (`FreePhysicalMemory` ~380MB/16GB) do `vmmemWSL` (VM nền Docker Desktop) chiếm 6.7GB sau khi build image nặng (torch, chromadb...) — không phải lỗi code hay thiếu VRAM thật sự | `wsl --shutdown` để giải phóng RAM (→ 5.3GB free), restart container — Ollama load model thành công |

**Kết luận hạ tầng:** không có lỗi trong code ứng dụng ở phần này; toàn bộ là vấn đề môi trường
(mirror flaky, thiếu wiring `.env`→container, resource contention của WSL2/Docker Desktop trên máy
GPU 4GB). Sự cố #2 là bug thật duy nhất và đã fix + commit.

## 2. Xác minh end-to-end (happy path)

Sau khi xử lý xong 4 sự cố trên: `docker compose ps` báo cả `api` và `ui` đều `Up`, `/health` trả
`{"status":"ok"}`, UI trả HTTP 200. Gửi 3 câu hỏi đơn giản (mỗi câu 1 domain tài liệu) qua
`POST /chat`:

| Câu hỏi | Nguồn trích dẫn | Kết quả |
|---|---|---|
| Quy trình onboarding gồm những bước nào? | `hr/checklist-onboarding.md` | Đúng, đủ 4 giai đoạn, không lẫn nguồn khác |
| Lương trả vào ngày nào hàng tháng? | `hr/chinh-sach-luong.md` | Đúng, ngắn gọn (ngày 08) |
| Quy chế chi tiêu nội bộ có gì đáng chú ý? | `finance/quy-che-chi-tieu-noi-bo.md` | Đúng, liệt kê đủ các điểm chính |

Retrieval không lẫn lộn giữa các domain (HR/Finance/Legal/Engineering) dù `data/raw` có 6 file
khác chủ đề — pipeline ingest → Chroma → retriever hoạt động đúng thiết kế.

## 3. Stress test — câu hỏi kết hợp 2 mảng tài liệu

Mục tiêu: kiểm tra hành vi khi câu hỏi đòi hỏi **tổng hợp/suy luận** giữa 2 nguồn thay vì chỉ trích
xuất trực tiếp 1 đoạn — đây là nơi RAG với LLM nhỏ dễ lộ hallucination nhất.

| # | Câu hỏi | Domain kết hợp | Kết quả |
|---|---|---|---|
| 1 | Thời gian thử việc tối đa theo luật, và khung onboarding 90 ngày công ty có phù hợp không? | Legal + HR | ⚠️ **Lỗi**: bịa tên luật ("Bộ luật Lao động - Thương thuyền" — không có thật), chỉ trích 1/4 mốc thời gian thử việc trong Điều 25 (bỏ sót 60 ngày cho bậc cao đẳng trở lên, 180 ngày cho quản lý), kết luận "90 ngày phù hợp quy định" là suy luận sai — luật giới hạn tối đa 60 ngày cho hầu hết vị trí chuyên môn |
| 2 | Trợ cấp thôi việc tính thế nào, quy chế chi tiêu nội bộ có đề cập không? | Legal + Finance | ✅ Đúng công thức, thành thật báo quy chế chi tiêu nội bộ không đề cập — không bịa |
| 3 | Nhân viên thử việc có được hưởng phụ cấp thâm niên + thưởng chuyên cần không? | HR + Finance (chính sách lương) | ⚠️ Suy diễn quá tay: tài liệu không nói rõ thử việc bị loại khỏi phụ cấp thâm niên, nhưng bot khẳng định chắc nịch "không được hưởng" và trích lý do (vi phạm nội quy) không liên quan tới câu hỏi |
| 4 | Tuần đầu onboarding có đào tạo code review không? | Engineering + HR | ⚠️ Tự mâu thuẫn trong cùng 1 câu trả lời: câu đầu nói đúng "không có thông tin cụ thể", câu sau đảo ngược thành "quy định bắt buộc ở giai đoạn 3" — hoàn toàn bịa, checklist thật chỉ có đào tạo an toàn lao động/PCCC/bảo mật |
| 5 | Công ty có chính sách làm việc từ xa (remote) không? | Ngoài phạm vi tài liệu (trap) | ✅ Thành thật báo không tìm thấy thông tin, không bịa |

**Phân tích:** retrieval (tìm đúng chunk/nguồn) chính xác trong cả 5/5 câu — vấn đề nằm ở **khả năng
suy luận của LLM** (`qwen2.5:3b-instruct`, chạy trên GPU 4GB VRAM) khi phải tổng hợp/so sánh giữa 2
nguồn thay vì trích dẫn thuần. Các câu chỉ cần "có/không có + trích dẫn thẳng" (#2, #5) model làm
tốt; các câu cần suy luận/so sánh số liệu (#1, #3, #4) model có xu hướng hallucinate chi tiết nghe
hợp lý nhưng sai hoặc tự mâu thuẫn. Đây là hạn chế đã biết của model 3B tham số, không phải lỗi ở
tầng retrieval/citation của code RAG.

## 4. Đánh giá tổng thể

**Hệ thống RAG hoạt động đúng thiết kế và sẵn sàng dùng ở mức demo/cá nhân:**
- Pipeline kỹ thuật (ingest → Chroma → retriever → LLM → API → UI → trích dẫn) chạy đúng end-to-end,
  không lỗi.
- Retrieval chính xác 8/8 câu hỏi test (3 đơn giản + 5 lắt léo) — luôn trích đúng nguồn liên quan,
  không lẫn domain.
- Model 3B đủ dùng cho câu hỏi tra cứu trực tiếp (fact lookup); **không đáng tin cậy cho câu hỏi đòi
  hỏi suy luận/so sánh liên tài liệu** — cần con người xác minh lại trước khi dùng làm căn cứ quyết
  định (đặc biệt các câu liên quan pháp luật/tuân thủ).

**Gợi ý cho bước tiếp theo (không chặn, tuỳ ưu tiên):**
1. Nếu cần độ chính xác cao hơn cho câu hỏi tổng hợp: thử `qwen2.5:7b-instruct` (nếu máy kham nổi
   VRAM) hoặc model khác mạnh hơn về suy luận tiếng Việt.
2. Bổ sung chỉ dẫn trong prompt (`app/chain.py::PROMPT`) yêu cầu model nói rõ khi không chắc chắn,
   và tách bạch rõ ràng khi trích dẫn nguyên văn vs. khi tự suy luận/tổng hợp.
3. Cân nhắc thêm bộ câu hỏi eval có đáp án tham chiếu (dù spec ban đầu loại RAGAS ra khỏi scope) nếu
   dự định dùng chatbot cho việc ra quyết định thật, không chỉ demo.
