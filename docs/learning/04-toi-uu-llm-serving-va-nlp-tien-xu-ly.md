# 04 — Ghi chú học: tối ưu LLM serving & tiền xử lý NLP cổ điển

> Ghi lại 2 buổi thảo luận (2026-09-2x) trước khi tạm dừng phát triển thêm cho dự án RAG Chatbot này, để tham khảo sau hoặc áp dụng cho dự án khác (Graph RAG).

---

## Phần 1 — 7 kỹ thuật tối ưu tốc độ LLM serving

**Insight quan trọng nhất:** phần lớn các kỹ thuật này **không sống ở tầng code RAG app** mà sống bên trong **inference engine** (chương trình chạy model, sinh token) — với dự án RAG Chatbot, engine đó là **Ollama** (chạy `llama.cpp` bên dưới). Bạn gọi `ChatOllama` trong `app/chain.py`, còn việc sinh token nhanh/chậm là việc của Ollama — không viết code "thêm" các kỹ thuật này ở tầng app được.

| # | Kỹ thuật | Giải quyết gì | Sống ở tầng nào | Áp dụng cho RAG Chatbot? |
|---|---|---|---|---|
| 1 | **Speculative Decoding** | Model nhỏ (draft) đoán trước vài token, model lớn (target) chỉ xác nhận hàng loạt thay vì tự sinh từng token | Bên trong engine (llama.cpp hỗ trợ thử nghiệm) | ❌ Cần thêm 1 model draft load song song → tốn RAM thêm trên máy hạn chế; lợi ích chưa chắc bù được chi phí. |
| 2 | **KV Cache** | Không tính lại attention cho token đã sinh, chỉ tính token mới | Bên trong engine, **luôn bật mặc định** ở mọi framework hiện đại | ✅ Đã có sẵn tự động — không có gì để code thêm. |
| 3 | **PagedAttention** | Quản lý KV cache theo "trang" nhỏ để nhiều request share GPU hiệu quả, đỡ phân mảnh | Đặc trưng riêng của **vLLM** | ❌ Ollama không dùng cơ chế này; sinh ra cho use case nhiều người dùng đồng thời trên 1 GPU dùng chung. |
| 4 | **FlashAttention** | Tối ưu kernel GPU tính attention nhanh hơn, ít bộ nhớ hơn | Bên trong engine, cần build hỗ trợ CUDA | 🟡 Tự động nếu bản Ollama đang dùng có hỗ trợ — không có gì để tự thêm ở tầng app. |
| 5 | **Continuous Batching** | Request mới được "nhét" vào batch đang chạy dở, không đợi batch cũ xong | Kỹ thuật serving của vLLM/TGI cho nhiều người dùng cùng lúc | ❌ Chỉ có giá trị khi có nhiều request đồng thời liên tục — không phải use case hiện tại. |
| 6 | **Model Pruning** | Cắt bớt weight/layer/head ít quan trọng để model nhẹ hơn | Cần hạ tầng train/fine-tune riêng | ❌ Không thực tế tự làm; đã có lợi ích tương đương qua dùng model quant sẵn (GGUF) tải từ Ollama. |
| 7 | **Smaller Model** | Chọn model nhỏ hơn, đủ dùng, thay vì lớn nhất có thể | Tầng chọn cấu hình — kiểm soát được | ✅ **Đã áp dụng** — `app/config.py` mặc định `qwen2.5:7b-instruct`, đổi qua `.env` sang `qwen2.5:3b-instruct` khi chạy trên laptop 16GB RAM. |

**Điểm mù đáng biết (chưa cần làm ngay):** nếu sau này có nhiều người dùng hỏi đồng thời (chục request/giây), Ollama sẽ thành nút thắt cổ chai — lúc đó `PagedAttention` + `Continuous Batching` (tức đổi từ Ollama sang **vLLM** làm serving engine) mới đáng cân nhắc. Ở quy mô hiện tại là tối ưu sớm.

---

## Phần 2 — 6 kỹ thuật tiền xử lý NLP cổ điển

**Insight quan trọng nhất:** dự án có **2 tầng tìm kiếm khác nhau**, và các kỹ thuật này chỉ nên áp dụng cho **1 trong 2 tầng**:

| Tầng | Cách hoạt động | Có nên tiền xử lý kiểu cổ điển? |
|---|---|---|
| **BM25** (`app/hybrid_retriever.py`) — đếm từ khoá khớp chính xác | Chuẩn hoá đồng nhất 2 phía (tài liệu + câu hỏi) càng dễ khớp | ✅ Có — đúng use case sinh ra các kỹ thuật này |
| **Dense/embedding** (BGE-m3 qua Chroma) — hiểu ý nghĩa | Model transformer học từ văn bản tự nhiên; cắt bớt trước khi embed thường làm **mất tín hiệu** | ❌ Không nên — dự án hiện không làm bước này trước khi embed, đúng |

| # | Kỹ thuật | Đã áp dụng chưa (đối chiếu `tokenize()` trong `app/hybrid_retriever.py`) | Ghi chú |
|---|---|---|---|
| 1 | **Stopword Removal** | ❌ Chưa | BM25 tự giảm trọng số từ phổ biến qua IDF — lợi ích thêm không rõ, rủi ro xoá nhầm từ có nghĩa (vd "không" mang tính phủ định). |
| 2 | **Punctuation Removal** | ✅ Đã có (gián tiếp qua regex `\w+`) | |
| 3 | **Word Segmentation** | 🟡 Có nhưng chưa "đúng nghĩa" — hiện tách theo âm tiết, "học máy" → `["hoc","may"]`, chưa ghép cụm `hoc_may` | Xem mục "Thử nghiệm" bên dưới. |
| 4 | **Lemmatization** | ❌ Không áp dụng — **và không cần** | Tiếng Việt là ngôn ngữ đơn lập (isolating), từ không biến đổi hình thái theo thì/số/ngôi như tiếng Anh — bài toán này về cơ bản không tồn tại. |
| 5 | **Lowercasing** | ✅ Đã có (`text.lower()`) | |
| 6 | **Stemming** | ❌ Không áp dụng — **và không cần** | Cùng lý do Lemmatization — cắt hậu tố kiểu "-ing/-er/-s" không có ý nghĩa với tiếng Việt (không có hậu tố ngữ pháp để cắt). |

### Thử nghiệm Word Segmentation (bắt đầu, chưa hoàn tất)

Đã cài `pyvi` (thư viện tách từ tiếng Việt nhẹ, dựa CRF, không cần torch) và viết script benchmark [scripts/quality_fixtures/eval_word_segmentation_bm25.py](../../scripts/quality_fixtures/eval_word_segmentation_bm25.py) — so sánh Recall@4/MRR của BM25 khi tokenize có ghép âm tiết thành từ (qua `ViTokenizer`) so với tokenize hiện tại, trên gold set nhỏ có sẵn (18 câu hỏi / `so-tay-nhan-vien-tong-hop.md`).

**⚠️ Chưa chạy để có kết quả** — dự án tạm dừng phát triển thêm trước khi hoàn tất thử nghiệm này. Lưu ý quan trọng đã xác định trước: gold set dùng câu hỏi **không dấu** (giống người dùng gõ thật), trong khi `ViTokenizer` được huấn luyện trên văn bản **có dấu** — kết quả phía câu hỏi có thể không phản ánh đúng tiềm năng thật của word segmentation (chỉ áp dụng tốt chắc chắn cho phía tài liệu, vốn có dấu đầy đủ).

**Nếu quay lại dự án này sau:** chạy `python scripts/quality_fixtures/eval_word_segmentation_bm25.py` để xem kết quả, rồi quyết định có đưa vào `app/hybrid_retriever.py::tokenize()` thật hay không — đúng nguyên tắc "benchmark trước khi đổi" đã áp dụng xuyên suốt dự án.
