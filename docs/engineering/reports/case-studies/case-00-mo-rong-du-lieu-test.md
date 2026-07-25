[← Về index](index.md)

# Case 0 (bổ trợ): Chiến lược mở rộng bộ tài liệu test

_Gộp về từ `2026-07-22-rag-chatbot-simple-solutions-log.md` (2026-07-23, file đó đã xoá), sau đó tách ra file riêng này khi chia nhỏ `data-quality-solutions-log.md` (2026-07-23, phiên sau)._

**Bối cảnh:** dự định tăng số lượng tài liệu lên khoảng 5 lần so với hiện tại (6 file, ~147KB text, 172 chunk).

**Đánh giá quy mô:** 5x ước tính ra khoảng ~735KB text, ~860 chunk — vẫn rất nhỏ so với ngưỡng rủi ro đã ghi trong risk-assessment gốc (đã archive, xem `../archive/`) — Chroma single-node bắt đầu gặp vấn đề ở khoảng **1 triệu vector**; nghiên cứu về suy giảm accuracy theo corpus size cũng chỉ thấy hiệu ứng rõ khi vượt mốc ~1 triệu token. Ở mức 860 chunk, thấp hơn ngưỡng đó khoảng 3 bậc độ lớn — **không phải vấn đề hạ tầng**, chỉ là vấn đề công sức tạo/kiếm nội dung.

**Quyết định nguồn dữ liệu:** ưu tiên **AI-generate** làm nguồn chính, không dùng cách chắp vá dataset GitHub/Kaggle. Lý do:
- Mục đích tăng dữ liệu lần này chủ yếu để **có đủ corpus kiểm thử các case rủi ro đã liệt kê** (trùng lặp, dữ liệu cũ, sai thư mục, tên file không khớp nội dung...) — AI-generate cho phép chủ động cấy đúng lỗi cần test vào đúng chỗ, việc gần như không thể làm được với dataset có sẵn trên Kaggle/GitHub (không ai đóng gói sẵn dataset có lỗi "tên file đúng nhưng nội dung sai" theo ý mình cần).
- Giữ đúng nguyên tắc đã chốt từ đầu project (spec pivot): chỉ dùng dữ liệu tự tạo/giả lập hoặc nguồn công khai rõ license, không dùng dữ liệu thật/nhạy cảm — dataset Kaggle/GitHub thường không rõ license thương mại, có rủi ro dính PII thật nếu không rà soát kỹ.
- Chắp vá dataset ngoài còn tốn công tái cấu trúc để khớp 4 phòng ban giả lập hiện có (hr/legal/finance/engineering) — tổng công sức thường cao hơn generate thẳng theo đúng khuôn.
- Nghiên cứu 2026 xác nhận: synthetic test data giảm ~90% thời gian chuẩn bị so với thu thập/gán nhãn thủ công, và là lựa chọn phù hợp khi cần môi trường test có kiểm soát (controlled testing) — đúng nhu cầu hiện tại là verify cơ chế phát hiện lỗi, không phải benchmark chất lượng ngôn ngữ tự nhiên.

Có thể bổ sung thêm vài tài liệu **thật, public domain/CC-license rõ ràng** (như 2 file gốc lấy từ GitLab Handbook và Bộ luật Lao động) để giữ đa dạng văn phong thật, nhưng không phải nguồn chính.

**Việc cần làm khi thực thi (chưa làm, ghi lại để nhớ):** khi sinh 5x tài liệu, chủ động trộn vào một tỷ lệ nhỏ (ví dụ 10-15%) các ví dụ lỗi đã biết trước ứng với case 02-10, kèm 1 file `known_issues.json` ghi rõ file nào cố ý lỗi gì — làm test oracle cho các cơ chế phát hiện sẽ xây ở các case sau (đã áp dụng đúng tinh thần này cho [case 06](case-06-dinh-dang-kem-cho-llm.md), xem `tests/fixtures/case6/known_issues.json`).

**Trạng thái ban đầu:** đã thống nhất hướng nguồn dữ liệu, chưa thực hiện sinh dữ liệu 5x.

## Cập nhật 2026-07-23 (phiên sau) — đảo ngược quyết định nguồn dữ liệu

**Lý do đảo ngược:** dự án cần đưa vào CV với deadline nộp cuối tuần này (2 vị trí Data Engineer/AI Engineer), cần corpus **thật, quy mô 10k+** — mức tối thiểu để chứng minh pipeline chạy được ở quy mô "dự án RAG thực sự", không chỉ là fixture test nhỏ. AI-generate/synthetic vẫn đúng cho mục đích cấy lỗi có kiểm soát (đã dùng xuyên suốt case 01-11, giữ nguyên cho mục đích đó), nhưng **không thay thế được** một corpus thật ở quy mô lớn khi mục tiêu đổi sang "chứng minh quy mô + đo Recall@k thật" cho CV.

**Ràng buộc kỹ thuật phát hiện được:** sandbox verify của phiên làm việc này **chặn mạng tới huggingface.co/raw.githubusercontent.com/dumps.wikimedia.org** qua allowlist proxy (xác minh trực tiếp bằng `curl` — trả về `403` kèm header `X-Proxy-Error`/`"403 tu proxy sau CONNECT"`), chỉ `pypi.org`/`files.pythonhosted.org` truy cập được. Vì vậy **không thể tự tải corpus thật ngay trong sandbox này** — đã chuẩn bị sẵn 2 script để chạy trên máy người dùng (có mạng đầy đủ), theo đúng pattern đã dùng cho BGE-m3/Ollama xuyên suốt dự án (mô hình nặng/cần mạng đều chạy thật trên máy người dùng, sandbox chỉ verify logic):

1. **`scripts/fetch_real_corpus.py`** — Wikipedia tiếng Việt (`wikimedia/wikipedia`, config `20231101.vi`, CC BY-SA 4.0, qua thư viện `datasets`, không cần đăng nhập) — văn bản thật, đa dạng chủ đề, dùng để test pipeline (chunking/dedup/dept-classify/ingest) ở quy mô 10k+ **thật** (khác `stress_test_scale.py` — dùng template lặp lại + FakeEmbeddings, chỉ test cơ chế).
2. **`scripts/fetch_zalo_legal_corpus.py`** — **Zalo AI Challenge 2021 Legal Text Retrieval** (qua Hugging Face `GreenNode/zalo-ai-legal-text-retrieval-vn`, MIT license, hiện là task `ZacLegalTextRetrieval` trong MTEB — Massive Text Embedding Benchmark, đã được dùng trong nghiên cứu học thuật về embedding tiếng Việt): **61.4k văn bản luật thật + 818 câu hỏi thật + 793 cặp liên quan đã gán nhãn thật**. Đây là nguồn **quan trọng nhất cho CV** vì có sẵn ground-truth relevance — cho phép đo Recall@k/MRR **thật** trên benchmark thật (không phải suy đoán), xem [báo cáo tối ưu retrieval & serving](../technical-reports/retrieval-serving-optimization-report.md) và `scripts/eval_zalo_recall.py`.

**Về tỷ lệ dữ liệu "chất lượng":** benchmark Zalo (61k+ văn bản luật thật, đã qua peer-review dạng cuộc thi AI công khai + tái sử dụng trong MTEB) tự nó đã vượt xa mốc 10k+ với 100% là dữ liệu thật — không cần trộn thêm synthetic để đạt tỷ lệ "chất lượng" tối thiểu. 4 department fixture gốc (hr/finance/legal/engineering, case 01-11) vẫn giữ nguyên vai trò minh hoạ pipeline xử lý lỗi có kiểm soát, không bị thay thế.

**Trạng thái (cập nhật 2026-07-25):** đã chạy xong trên máy người dùng — Recall@4/MRR thật và p95 latency thật đã đo đầy đủ, xem [báo cáo tối ưu retrieval & serving](../technical-reports/retrieval-serving-optimization-report.md).

---
[← Về index](index.md)
