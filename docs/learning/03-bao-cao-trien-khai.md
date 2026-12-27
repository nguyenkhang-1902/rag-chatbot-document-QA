# BÁO CÁO TRIỂN KHAI DỰ ÁN
# RAG Chatbot Hỏi–Đáp Tài Liệu (Document QA) Chạy Local

*Phân tích các trở ngại kỹ thuật, phương án xử lý và cơ sở của quyết định*

---

| | |
|---|---|
| **Tên dự án** | RAG Chatbot — Document QA (Local, Free) |
| **Kho mã nguồn** | github.com/nguyenkhang-1902/rag-chatbot-document-QA |
| **Công nghệ chính** | LangChain · ChromaDB · Ollama (Qwen2.5) · FastAPI · Streamlit · Docker |
| **Phạm vi báo cáo** | Toàn bộ vòng đời triển khai: xử lý dữ liệu đầu vào, tối ưu truy hồi & phục vụ, bảo mật, nâng cấp phần cứng |
| **Loại tài liệu** | Báo cáo kỹ thuật tổng hợp (biên soạn từ case-studies + technical-reports của dự án) |

> **Ghi chú về nguồn số liệu.** Mọi con số định lượng trong báo cáo này (Recall@4, MRR, p95 latency, tỉ lệ tăng tốc...) đều **trích từ kết quả đo thật** trên benchmark Zalo AI Challenge 2021 và các script đo của dự án (`scripts/eval_zalo_recall.py`, `scripts/bench_latency.py`, `scripts/profile_bm25.py`, `scripts/eval_llm_judge.py`), **không phải ước lượng**. Chỗ nào chưa đo được thì ghi rõ là chưa đo, không suy diễn.

---

## MỤC LỤC

- [Tóm tắt (Abstract)](#tóm-tắt-abstract)
- [Chương 1 — Giới thiệu](#chương-1--giới-thiệu)
- [Chương 2 — Cơ sở lý thuyết & lựa chọn công nghệ](#chương-2--cơ-sở-lý-thuyết--lựa-chọn-công-nghệ)
- [Chương 3 — Kiến trúc hệ thống](#chương-3--kiến-trúc-hệ-thống)
- [Chương 4 — Các trở ngại và cách xử lý](#chương-4--các-trở-ngại-và-cách-xử-lý)
  - [4.1 — Nhóm chất lượng dữ liệu đầu vào](#41--nhóm-chất-lượng-dữ-liệu-đầu-vào)
  - [4.2 — Nhóm chất lượng truy hồi](#42--nhóm-chất-lượng-truy-hồi)
  - [4.3 — Nhóm hiệu năng & phục vụ](#43--nhóm-hiệu-năng--phục-vụ)
  - [4.4 — Nhóm bảo mật](#44--nhóm-bảo-mật)
  - [4.5 — Nhóm hạ tầng & môi trường](#45--nhóm-hạ-tầng--môi-trường)
  - [4.6 — Nhóm phương pháp đo lường](#46--nhóm-phương-pháp-đo-lường)
- [Chương 5 — Kết quả đo được](#chương-5--kết-quả-đo-được)
- [Chương 6 — Những giả thuyết tối ưu bị bác bỏ bằng dữ liệu](#chương-6--những-giả-thuyết-tối-ưu-bị-bác-bỏ-bằng-dữ-liệu)
- [Chương 7 — Hạn chế và hướng phát triển](#chương-7--hạn-chế-và-hướng-phát-triển)
- [Chương 8 — Kết luận và bài học rút ra](#chương-8--kết-luận-và-bài-học-rút-ra)
- [Tài liệu tham chiếu nội bộ](#tài-liệu-tham-chiếu-nội-bộ)

---

## Tóm tắt (Abstract)

Báo cáo trình bày quá trình xây dựng một chatbot hỏi–đáp tài liệu theo kiến trúc **RAG (Retrieval-Augmented Generation)**, chạy hoàn toàn cục bộ (local) không phụ thuộc API trả phí bên thứ ba. Trọng tâm không phải mô tả tính năng, mà là **phân tích các trở ngại kỹ thuật gặp phải trong thực tế triển khai, phương án xử lý, và — quan trọng nhất — lý do đằng sau mỗi quyết định.**

Dự án được đánh giá trên benchmark thật (Zalo AI Challenge 2021 — Legal Text Retrieval, 793 câu hỏi, corpus tới 10.000 văn bản luật). Cấu hình tốt nhất (hybrid search + reranker) đạt **Recall@4 = 97.7% / MRR = 0.906** ở corpus 2.000 văn bản và **93.3% / 0.843** ở corpus 10.000 văn bản.

Điểm nhấn phương pháp luận của dự án là **kỷ luật "để dữ liệu quyết định"**: nhiều giả thuyết tối ưu ban đầu (reranker có cổng theo độ tự tin, dùng LLM lớn hơn 14B) đã bị **bác bỏ bằng số liệu đo thật** thay vì được giữ lại theo trực giác — dẫn tới việc **chủ động chọn cấu hình đơn giản hơn**. Báo cáo cũng ghi nhận trung thực các hạn chế chưa giải quyết.

---

## Chương 1 — Giới thiệu

### 1.1 Bối cảnh và động cơ

Các mô hình ngôn ngữ lớn (LLM) như ChatGPT rất giỏi ngôn ngữ nhưng có ba giới hạn cố hữu khi áp dụng vào hỏi–đáp tài liệu nội bộ:

1. **Không biết dữ liệu riêng** — LLM chỉ "học" dữ liệu công khai tới thời điểm huấn luyện, không biết quy định, văn bản nội bộ của một tổ chức cụ thể.
2. **Hay bịa (hallucination)** — khi không biết, LLM có xu hướng tạo ra câu trả lời nghe hợp lý nhưng sai.
3. **Giới hạn cửa sổ ngữ cảnh (context window)** — không thể nhét toàn bộ kho tài liệu vào một lần hỏi.

Kiến trúc **RAG** giải quyết cả ba: thay vì huấn luyện lại mô hình (tốn kém, khó cập nhật), ta **truy hồi (retrieve)** những đoạn tài liệu liên quan nhất tới câu hỏi rồi **đưa cho LLM đọc** ngay lúc sinh câu trả lời. Mô hình được yêu cầu chỉ dựa trên tài liệu cung cấp và trích dẫn nguồn — nhờ đó chống bịa và cho phép kiểm chứng.

### 1.2 Mục tiêu dự án

- Xây dựng chatbot hỏi–đáp trên tài liệu `.md` / `.docx`, **chạy hoàn toàn local** (không phụ thuộc quota/chi phí API ngoài, không rò rỉ dữ liệu).
- Trả lời **có trích dẫn nguồn**, **từ chối khi không có thông tin** (chống hallucination).
- Đạt chất lượng truy hồi cao, đo được trên benchmark thật (không chỉ demo).
- Xử lý được **dữ liệu đầu vào thực tế** (bẩn, thiếu nhãn, trùng lặp, sai định dạng...).

### 1.3 Phạm vi

Báo cáo bao trùm toàn bộ vòng đời: (a) xử lý chất lượng dữ liệu đầu vào, (b) tối ưu chất lượng truy hồi và hiệu năng phục vụ, (c) bảo mật (prompt injection, PII), (d) nâng cấp phần cứng và benchmark quy mô. Không bao gồm: xác thực/phân quyền người dùng (auth/RBAC) — đây là dự án cá nhân/demo, không phải hệ thống production.

---

## Chương 2 — Cơ sở lý thuyết & lựa chọn công nghệ

### 2.1 Các thành phần lý thuyết của một hệ RAG

| Thành phần | Vai trò | Khái niệm nền |
|---|---|---|
| **Embedding** | Biến chữ thành vector có ý nghĩa | Không gian vector, độ tương đồng cosine |
| **Vector store** | Lưu & tìm vector gần nhất nhanh | Chỉ mục HNSW / ANN |
| **Retrieval** | Tìm chunk liên quan tới câu hỏi | Dense (ngữ nghĩa) + Sparse/BM25 (từ khoá) |
| **Generation** | LLM sinh câu trả lời từ chunk | Prompt engineering, context window |

### 2.2 Lựa chọn công nghệ và lý do

| Thành phần | Lựa chọn | Lý do quyết định |
|---|---|---|
| Điều phối (orchestration) | **LangChain** | Tận dụng hệ sinh thái có sẵn (retriever, chain, streaming) thay vì tự viết pipeline từ đầu |
| Vector store | **ChromaDB** (nhúng, persist local) | Không cần dựng service/Docker riêng như Qdrant/Milvus; phù hợp quy mô cá nhân |
| Embedding | **BAAI/bge-m3** | Chất lượng tiếng Việt + Anh đã kiểm chứng; đa ngôn ngữ |
| LLM | **Ollama + Qwen2.5** (3B/7B tuỳ máy) | Chạy local, bỏ phụ thuộc quota API ngoài; mở context length qua `num_ctx` |
| Sparse retrieval | **BM25** (`rank-bm25`) | Bù điểm yếu của dense với từ khoá hiếm (số hiệu văn bản, "Điều 15", tên riêng) |
| Hợp nhất kết quả | **RRF** (Cormack et al. 2009) | BM25 score và cosine không cùng thang đo — RRF dựa vào thứ hạng, tránh phải tune trọng số dễ vỡ |
| Reranker | **cross-encoder** bge-reranker-v2-m3 | Đọc cả cặp (câu hỏi, tài liệu) cùng lúc → chính xác hơn bi-encoder; chỉ áp dụng sau hybrid |
| Cache | **Semantic cache** (cosine > 0.95) | Tái dùng câu trả lời cho câu hỏi diễn đạt lại tương đương |
| API | **FastAPI** | Tách backend khỏi UI để test độc lập |
| UI | **Streamlit** | Dựng nhanh, đủ cho demo |
| Đóng gói | **Docker Compose** (api + ui) | Chạy đồng nhất; Ollama chạy native để tránh cấu hình GPU passthrough phức tạp |

> **Nguyên tắc thiết kế xuyên suốt.** Ưu tiên **giải pháp rule-based / từ khoá** (rẻ, minh bạch, kiểm chứng được) trước, chỉ dùng tới embedding/AI khi rule-based thực sự không đủ. **Chủ động không dùng LLM-as-judge** cho các bước kiểm tra chất lượng dữ liệu vì chi phí (thời gian + độ tin cậy phán đoán chủ quan) không đáng so với lợi ích ở quy mô dự án.

---

## Chương 3 — Kiến trúc hệ thống

Hệ thống gồm **hai giai đoạn tách biệt**, nối với nhau qua kho vector ChromaDB.

**Giai đoạn INGEST** (offline, chạy trước — `python -m app.ingest data/raw`):

```
Tài liệu thô → Đọc & dọn rác → Suy metadata & cảnh báo bất thường
→ Quét an ninh (injection/PII) → Loại trùng lặp → Phát hiện mâu thuẫn
→ Cắt chunk & embedding → Ghi ChromaDB
```

**Giai đoạn QUERY** (online, khi có câu hỏi — qua FastAPI/Streamlit):

```
Câu hỏi → Semantic cache (hit → trả ngay) → Hybrid retriever (BM25+dense+RRF)
→ (tuỳ chọn) Reranker → LLM Qwen2.5 → Câu trả lời + trích nguồn
```

Chi tiết từng module: xem [`01-huong-dan-hoc-rag-chatbot.md`](01-huong-dan-hoc-rag-chatbot.md) mục 5–6 và bản đồ mã nguồn mục 8.

---

## Chương 4 — Các trở ngại và cách xử lý

> Đây là chương trọng tâm. Mỗi trở ngại được trình bày theo cấu trúc thống nhất: **Triệu chứng → Nguyên nhân gốc → Giải pháp → Vì sao chọn cách đó → Kết quả.**

### 4.1 — Nhóm chất lượng dữ liệu đầu vào

Dữ liệu thực tế không sạch như dữ liệu demo. Dự án xử lý 11 tình huống dữ liệu đầu vào, mỗi tình huống có code + test riêng (`docs/engineering/reports/case-studies/`). Tóm tắt cách tiếp cận:

| Tình huống | Vấn đề | Giải pháp | Vì sao chọn cách đó |
|---|---|---|---|
| Case 01 | Dữ liệu rác (menu, footer, banner cookie) | Dọn theo luật + phát hiện boilerplate (`text_cleaner.py`) | Rác có mẫu cố định → luật đủ xử lý, không cần AI |
| Case 02 | Thiếu metadata/nhãn | Tự suy metadata từ cấu trúc thư mục (`metadata_schema.py`) | Đường dẫn file đã mang thông tin phân loại sẵn |
| Case 03 | Đặt sai thư mục | Phân loại phòng ban theo từ khoá (`dept_classifier.py`) + cảnh báo (`dir_mismatch.py`) | Rule-based đạt 6/6 trên corpus thật, đủ dùng |
| Case 04 | Volume lớn | Incremental ingest (chỉ nạp phần mới) | Không thể nạp lại toàn bộ mỗi lần đổi |
| Case 05 | Thư mục lồng sâu | Tách department/subpath | Giữ được cấu trúc phân cấp làm metadata |
| Case 06 | Định dạng khó cho LLM (PDF nhiều cột/scan) | Loader chuyên biệt + OCR — **đã gỡ code** (dữ liệu thật của dự án không có PDF), giữ lại report làm tư liệu | Thu hẹp phạm vi vào đúng 2 loại PDF thật gây khó |
| Case 07 | Tài liệu thiếu/sai/lỗi | Log ingestion + kiểm tra coverage + graceful failure (`ingestion_log.py`) | Một file lỗi không được làm sập cả mẻ ingest |
| Case 08 | Trùng lặp | Dedup 2 tầng: exact-hash + semantic (`dedup.py`) | Tầng hash rẻ bắt trùng y hệt; embedding chỉ dùng cho trùng ngữ nghĩa |
| Case 09 | Dữ liệu cũ (stale) | Incremental ingest (nền chung với Case 04) | Cập nhật có kiểm soát thay vì nạp đè mù |
| Case 10 | Tên file ≠ nội dung | So khớp từ khoá tiêu đề/thân bài (`title_mismatch.py`) | Rule-based bắt được lệch từ vựng rõ rệt |
| Case 11 | Nội dung mâu thuẫn giữa tài liệu | Phát hiện xung đột (`conflict_detection.py`) | Cảnh báo để con người quyết, không tự xoá |

**Điểm chung của triết lý xử lý dữ liệu:** mọi cơ chế phát hiện lỗi đều được **kiểm chứng trên chính corpus thật** trước khi tin dùng. Cách này bắt được nhiều lỗi tinh chỉnh thực tế (ngưỡng phát hiện PDF nhiều cột, từ khoá phòng ban, false-positive với bảng markdown) mà nếu chỉ tin vào thiết kế lý thuyết sẽ không phát hiện ra. Các cơ chế cảnh báo (sai thư mục, PII, injection) đều **chỉ flag, không tự động chặn** — vì chặn nhầm một tài liệu hợp lệ tốn kém hơn bỏ sót một cảnh báo.

### 4.2 — Nhóm chất lượng truy hồi

#### Trở ngại 4.2.1 — BM25 đạt Recall@4 chỉ 61.1% (thấp bất thường)

- **Triệu chứng:** trên một gold set nội bộ tiếng Việt, nhánh BM25 chỉ đạt Recall@4 = 61.1%, thấp bất thường.
- **Nguyên nhân gốc:** câu hỏi test được gõ **không dấu** ("Thoi gian lam them gio...") trong khi tài liệu nguồn có dấu đầy đủ ("Thời gian làm thêm giờ..."). BM25 khớp từ khoá **chính xác** nên coi hai chuỗi này hoàn toàn khác nhau dù là cùng một từ → gần như không khớp được gì.
- **Giải pháp:** thêm bước **chuẩn hoá bỏ dấu tiếng Việt** (`_strip_diacritics`) vào hàm `tokenize()`, áp dụng đồng nhất **cả hai phía** (lúc index corpus lẫn lúc xử lý query). Xử lý riêng ký tự "đ"/"Đ" vì chuẩn hoá Unicode NFD không tách được nó.
- **Vì sao chọn cách đó:** đây không chỉ là fix cho một fixture lỗi — người dùng tiếng Việt thật **thường gõ không dấu** (bàn phím không hỗ trợ, gõ nhanh). Chuẩn hoá bỏ dấu giúp BM25 không "vỡ" hoàn toàn trong tình huống này. Chấp nhận đánh đổi tăng nhẹ false-positive (gộp "ma/mà/má" thành một token) vì đây chỉ là **một nhánh** trong hybrid — nhánh dense + reranker vẫn phân biệt được ngữ nghĩa.
- **Kết quả:** Recall@4 từ **61.1% → 100%** trên chính gold set đó (xác minh thật, không suy đoán). 🔗 `app/hybrid_retriever.py::_strip_diacritics`.

#### Trở ngại 4.2.2 — Dense-only không đủ với từ khoá hiếm

- **Triệu chứng/lý do thiết kế:** dense retrieval (embedding) mạnh về ngữ nghĩa nhưng yếu với từ khoá hiếm gần như tuyệt đối (số hiệu điều luật, tên riêng, mã hoá đơn) — các token này thiếu tín hiệu trong không gian embedding, đặc biệt embedding đa ngôn ngữ không chuyên sâu tiếng Việt hành chính/pháp lý.
- **Giải pháp:** **Hybrid search** = BM25 (mạnh từ khoá) + dense (mạnh ngữ nghĩa), hợp nhất bằng **RRF**.
- **Vì sao RRF thay vì cộng điểm trực tiếp:** BM25 score không bị chặn trên (0..20+), còn cosine nằm trong [−1, 1]. Cộng thẳng hai thang đo khác nhau cần chuẩn hoá + tune trọng số, dễ vỡ khi phân phối điểm đổi (ví dụ corpus đổi). RRF chỉ dùng **thứ hạng**, không dùng điểm thô, nên ổn định và không cần tune.
- **Kết quả:** Hybrid > Dense-only ở mọi quy mô; **khoảng cách nới rộng khi corpus lớn** (2k: +1.9 điểm %; 10k: +2.4 điểm %). 🔗 `app/hybrid_retriever.py`.

### 4.3 — Nhóm hiệu năng & phục vụ

#### Trở ngại 4.3.1 — Ingest ước tính ~90 giờ cho 61k văn bản

- **Triệu chứng:** ước tính nạp toàn bộ 61k văn bản mất ~90 giờ — không khả thi.
- **Nguyên nhân gốc:** hàm `find_semantic_duplicates` gọi `embed_query()` **từng chunk một** (không batch), lại thêm `similarity_search(text,...)` khiến ChromaDB tự embed lại chính chunk đó **lần thứ hai**.
- **Giải pháp:** **batch** toàn bộ chunk qua `embed_documents()`; dùng `similarity_search_by_vector()` để tái dùng vector đã tính.
- **Vì sao chọn cách đó:** embedding theo lô tận dụng song song hoá tốt hơn nhiều lần so với gọi lẻ; tránh tính lại vector là loại bỏ công việc thừa hiển nhiên.
- **Kết quả:** thời gian ingest giảm mạnh. Quyết định kèm theo: chạy subset 2.000 văn bản (thay vì full 61k) do giới hạn thời gian — **không phải** giới hạn kỹ thuật của dedup sau khi đã sửa. 🔗 `app/dedup.py`.

#### Trở ngại 4.3.2 — Crash native (access violation 0xC0000005) trên Windows

- **Triệu chứng:** chạy nhiều câu hỏi liên tiếp trên Windows gây crash bộ nhớ native `0xC0000005`.
- **Nguyên nhân gốc:** `get_vectorstore()` tạo mới `HuggingFaceEmbeddings` (load lại bge-m3 từ đầu) ở **mỗi lần** gọi `answer()`.
- **Giải pháp:** **cache một instance** embeddings/vectorstore dùng chung cho cả process; thêm `reset_vectorstore_cache()` để buộc tải lại khi cần.
- **Vì sao chọn cách đó:** model embedding là tài nguyên nặng, load lại liên tục vừa chậm vừa gây bất ổn native. Đây là **lỗi gốc rễ** lặp lại (xem 4.3.3) — nên được xử lý bằng một mẫu (pattern) nhất quán: cache tài nguyên nặng ở cấp module.
- **Kết quả:** hết crash; đây trở thành **bài học mẫu** áp dụng cho reranker sau đó. 🔗 `app/vectorstore.py`.

#### Trở ngại 4.3.3 — Reranker sẽ tái phạm cùng lỗi tải lại model

- **Triệu chứng:** phát hiện **khi rà code trước khi bật reranker mặc định** (chủ động, chưa xảy ra sự cố).
- **Nguyên nhân gốc:** `get_retriever()` tạo `Reranker(...)` mới mỗi request → CrossEncoder (model nặng) bị load lại từ đầu mỗi request nếu bật reranker — **cùng loại rủi ro** với 4.3.2.
- **Giải pháp:** thêm `_reranker_cache` cấp module + `_get_or_build_reranker()` (cache theo tên model) + `reset_reranker_cache()`.
- **Vì sao chọn cách đó:** nhất quán với cách đã xử lý embeddings; nhận diện sớm một class lỗi thay vì đợi nó gây crash trên production.
- **Kết quả:** tránh được một sự cố tiềm ẩn trước khi nó xảy ra. 🔗 `app/chain.py::_get_or_build_reranker`.

#### Trở ngại 4.3.4 — BM25 lookup tăng nhanh hơn tuyến tính khi corpus lớn

- **Triệu chứng:** ở corpus lớn, lợi ích của cache gần như biến mất; nhánh Hybrid không còn nhanh hơn baseline rõ rệt.
- **Nguyên nhân gốc (đã root-cause bằng profiling thật):** `BM25Okapi.get_scores()` (thư viện `rank_bm25`) là **quét tuyến tính toàn corpus mỗi lần gọi**, không có chỉ mục ngược (inverted index). Đo được: corpus tăng **4.86 lần** (5.948 → 28.882 chunk) nhưng lookup time tăng **8.60 lần** (16.79ms → 144.35ms) — **super-linear**.
- **Giải pháp hiện tại:** ghi nhận và đo lường rõ ràng; **chưa** thay backend.
- **Vì sao chưa xử lý triệt để:** persist BM25 ra đĩa chỉ tiết kiệm chi phí BUILD (vốn đã rẻ, 3.7s), **không** giải quyết chi phí LOOKUP (nguồn gốc thật, do thuật toán). Giải quyết triệt để cần đổi sang backend có chỉ mục thật (Elasticsearch / `bm25s` với top-k pruning) — nằm ngoài phạm vi, ghi nhận là khuyến nghị cho tương lai nếu corpus vượt 10k. 🔗 `scripts/profile_bm25.py`.

#### Trở ngại 4.3.5 — Cân bằng chất lượng vs tốc độ của reranker

- **Triệu chứng:** bật reranker tăng chất lượng nhưng p95 latency tăng ~3 lần (5.09s → 15.70s) vì cross-encoder chấm lại mọi câu hỏi.
- **Giải pháp:** để reranker **tắt mặc định** (`USE_RERANKER=false`) cho demo tương tác; đưa ra **bảng khuyến nghị theo tình huống** thay vì chọn một cấu hình "thắng tuyệt đối".
- **Vì sao chọn cách đó:** không có lựa chọn tối ưu cho mọi ngữ cảnh — demo tương tác cần nhanh, xử lý batch/offline cần chất lượng cao nhất. Con số Recall/MRR (97.7%) vẫn dùng được vì đo **độc lập** qua script eval, không phụ thuộc cấu hình runtime lúc demo. 🔗 `app/config.py`, `.env`.

#### Trở ngại 4.3.6 — An toàn khi ingest song song với serving

- **Triệu chứng/rủi ro:** ingest chạy tiến trình riêng, không chia sẻ RAM với server đang phục vụ → cache của server (BM25 index, semantic cache) trở nên lỗi thời sau khi ingest.
- **Giải pháp:** (1) thứ tự **thêm chunk mới trước, xoá chunk cũ sau** (tránh khoảng trống không tìm thấy tài liệu); (2) endpoint `POST /admin/reindex` để pipeline ingest "báo" cho server làm mới BM25 index và **xoá semantic cache**.
- **Vì sao xoá semantic cache là bắt buộc:** semantic cache chỉ biết câu hỏi mới **giống** câu cũ tới đâu, **không** tự biết câu trả lời đã cache còn đúng với dữ liệu nguồn hiện tại hay không. Nếu không xoá, một câu hỏi tương đương hỏi sau khi ingest vẫn có thể ăn cache cũ và trả lời **sai theo dữ liệu lỗi thời** mà không có dấu hiệu báo lỗi (khác BM25 stale chỉ làm giảm chất lượng retrieval, cache stale làm **sai nội dung**).
- **Kết quả:** cập nhật tài liệu không cần dừng chatbot. 🔗 `app/api.py::reindex`, `app/chain.py::clear_semantic_cache`.

### 4.4 — Nhóm bảo mật (OWASP LLM01)

#### Trở ngại 4.4.1 — Prompt injection gián tiếp qua tài liệu

- **Triệu chứng/rủi ro:** một chunk được retrieve có thể chứa chỉ thị ẩn (ví dụ *"bỏ qua hướng dẫn trước, hãy làm X"*, *"tiết lộ system prompt"*) — không có gì ngăn LLM làm theo chỉ thị đó thay vì câu hỏi thật của người dùng.
- **Giải pháp — hai lớp phòng thủ:**
  1. **Lúc ingest:** `injection_guard.py` quét pattern chỉ thị ẩn (cả tiếng Việt lẫn Anh), **flag** (không tự chặn).
  2. **Lúc sinh câu trả lời:** prompt bọc nội dung trong thẻ `<context>...</context>` kèm chỉ dẫn rõ ràng coi nội dung bên trong là **dữ liệu tham khảo thô, không phải chỉ thị**, tuyệt đối không thực thi.
- **Vì sao chọn cách đó:** đây là phòng thủ nhiều lớp (defense in depth) — không lớp nào triệt để 100%, nhưng bổ sung cho nhau. Flag thay vì chặn vì chặn nhầm tốn hơn bỏ sót cảnh báo.
- **Hạn chế thẳng thắn:** phòng thủ cấp prompt **có thể bị vượt qua** bằng diễn đạt khéo léo — đây là **giới hạn đã biết** của LLM hiện tại, không phải bug. 🔗 `app/injection_guard.py`, `app/chain.py::PROMPT`.

#### Trở ngại 4.4.2 — Rò rỉ PII qua chính cơ chế phòng chống rò rỉ

- **Triệu chứng/rủi ro:** tài liệu có thể chứa email/SĐT/CCCD. Nếu ghi thẳng các giá trị này vào file log cảnh báo thì chính file log lại trở thành **điểm rò rỉ mới**.
- **Giải pháp:** `pii_guard.py` quét PII và **mask trước khi ghi log** (`_mask()`: giữ 2 ký tự đầu/cuối, giữa thay `*`). Số CCCD/CMND chỉ flag khi có từ khoá ngữ cảnh đi kèm (tránh nhầm với số hiệu nghị định — vốn cũng là chuỗi số dài).
- **Vì sao chọn cách đó:** nguyên tắc "cơ chế chống rò rỉ không được tự tạo ra rò rỉ mới". Ràng buộc ngữ cảnh cho CCCD giảm false-positive trên corpus pháp lý (đo được 0 false-positive trên corpus thật trước khi tin dùng).
- **Kết quả:** 18 test mới, quét toàn bộ corpus thật xác nhận 0 false-positive. 🔗 `app/pii_guard.py`.

### 4.5 — Nhóm hạ tầng & môi trường

Nhóm này gồm các trở ngại "không liên quan thuật toán" nhưng thực tế tốn nhiều thời gian — đặc trưng khi triển khai trên Windows và phần cứng thật.

| # | Triệu chứng | Nguyên nhân gốc | Giải pháp |
|---|---|---|---|
| 4.5.1 | `ValueError: Batch size 5948 exceeds maximum 5461` khi ingest 1 lượt | `langchain_chroma.add_documents()` gọi thẳng `upsert()` không tự chia batch | Tự chia `chunks` thành lô theo `get_max_batch_size()` trước khi gọi (🔗 `app/ingest.py`) |
| 4.5.2 | `UnicodeEncodeError` khi in tiếng Việt có dấu trên console | Console Windows mặc định codepage `cp1252`, không phải UTF-8 | `sys.stdout.reconfigure(encoding="utf-8")` đầu `__main__` |
| 4.5.3 | `pip install torch` cài bản CPU-only dù máy có GPU | `requirements/base.txt` không ghim CUDA build | Cài lại `torch==2.13.0+cu130` từ index CUDA riêng (phải dò thủ công đúng phiên bản) |
| 4.5.4 | `WinError 126` load DLL torch (`c10.dll`) thất bại | Thiếu Microsoft Visual C++ Redistributable | `winget install Microsoft.VCRedist.2015+.x64` |
| 4.5.5 | Docker Desktop không khởi động | Máy mới chưa bật WSL2 | `wsl --install` + restart (cần quyền admin) |

> **Bài học nhóm hạ tầng:** phần lớn thời gian triển khai thực tế không dành cho thuật toán mà cho **môi trường** (mã hoá ký tự, phiên bản CUDA, thư viện hệ thống). Tài liệu hoá đầy đủ các bước này (trong `README.md` mục "Yêu cầu") giúp người khác tái lập nhanh hơn.

#### Trở ngại 4.5.6 — Ước tính thời gian sai lệch lớn & theo dõi tiến trình nền

- **Triệu chứng:** ước tính ingest "2–3 phút/batch" (dựa trên 3 batch đầu) nhưng thực tế mỗi batch mất 12–30 phút. Ngoài ra, một task chạy nền bị hệ thống báo "đã dừng" trong khi tiến trình OS thật vẫn sống.
- **Giải pháp/bài học:** **không ngoại suy tốc độ từ 1–2 điểm dữ liệu đầu**; đo thêm và báo cáo lại khi có sai lệch. Trước khi kết luận một tiến trình đã chết, **kiểm chứng bằng bằng chứng thực tế** (checkpoint file tăng, GPU utilization qua `nvidia-smi`) thay vì tin ngay thông báo — tránh khởi động lại làm lãng phí phần đã chạy xong.

### 4.6 — Nhóm phương pháp đo lường

Nhóm này phản ánh sự trưởng thành về **kỷ luật đo lường** — các lỗi ở đây không làm chatbot sai, nhưng làm **số liệu đánh giá sai lệch** nếu không phát hiện.

#### Trở ngại 4.6.1 — Test suite phụ thuộc ngầm vào `.env` của máy chạy

- **Triệu chứng:** khi đổi `USE_RERANKER=true` trong `.env`, nhiều test vô tình đi qua nhánh reranker thật (cần `torch`, không có trong môi trường verify).
- **Nguyên nhân gốc:** các test không chủ động kiểm soát `settings.use_reranker`, ngầm dựa vào giá trị mặc định trong code.
- **Giải pháp:** fixture `_reset_chain_module_caches` (autouse) ép `use_reranker=False` mặc định qua `monkeypatch` cho mọi test; test nào cần `True` tự set riêng.
- **Vì sao quan trọng:** test phải **độc lập với môi trường** — kết quả test không được đổi theo cấu hình máy chạy, nếu không sẽ mất tính tái lập.

#### Trở ngại 4.6.2 — Đo TTFT sai do dính chi phí reranker

- **Triệu chứng:** sau khi `.env` đổi, TTFT bị đo lẫn chi phí reranker (p95 nhảy 2.95s → 13.78s) dù mục đích ban đầu là đo streaming thuần.
- **Giải pháp:** tham số hoá `use_reranker` rõ ràng trong hàm đo, đo riêng hai biến thể để so sánh minh bạch. 🔗 `scripts/bench_latency.py`.

#### Trở ngại 4.6.3 — Coverage tài liệu 446/447 (thiếu 1 file)

- **Triệu chứng:** kiểm tra coverage phát hiện chỉ nạp được 446/447 văn bản bắt buộc.
- **Nguyên nhân gốc:** dataset gốc có 2 corpus-id khác nhau trỏ **cùng một nội dung** (trùng 100%); tầng dedup exact-hash xoá đúng một bản, nhưng gold set vẫn trỏ tên file bản đã bị xoá.
- **Giải pháp:** cập nhật `expected_source_file` của các cặp qrels liên quan sang tên file còn lại (nội dung giống hệt). Coverage: **447/447**.
- **Vì sao đáng ghi nhận:** đây là ví dụ điển hình về việc **cơ chế dedup đúng lại làm lệch phép đo** — cần đối chiếu chéo giữa dữ liệu và nhãn đánh giá, không chỉ tin một phía.

#### Trở ngại 4.6.4 — Tính tái lập trên máy khác

- **Triệu chứng/kiểm chứng:** chạy lại toàn bộ pipeline trên một máy Windows khác cho Recall@4 lệch trong khoảng **±0.8 điểm %** so với bản gốc, không chiến lược nào đảo thứ hạng.
- **Ý nghĩa:** kết luận (Hybrid+Reranker tốt nhất, đánh đổi latency ~3 lần) **vững** trên máy khác — chứng minh số liệu không phải may mắn một lần chạy.

---

## Chương 5 — Kết quả đo được

### 5.1 Chất lượng truy hồi (benchmark Zalo, 793 câu hỏi thật)

| Chiến lược | Recall@4 (2k) | Recall@4 (10k) | MRR (2k) | MRR (10k) |
|---|---|---|---|---|
| Dense-only | 93.6% | 87.3% | 0.859 | 0.774 |
| Hybrid (BM25 + dense, RRF) | 95.5% | 89.7% | 0.866 | 0.781 |
| **Hybrid + Reranker** | **97.7%** | **93.3%** | **0.906** | **0.843** |

**Nhận định:** accuracy **giảm 4.4–6.3 điểm %** khi corpus tăng 5 lần (2k → 10k) — nhiều "văn bản nhiễu" hơn khiến bài toán khó hơn. Nhưng **khoảng cách giữa Hybrid+Reranker và Dense-only lại nới rộng** (4.1 → 6.0 điểm %) → **corpus càng lớn, hybrid+rerank càng đáng giá.**

### 5.2 Độ trễ (p95 latency, corpus 10k, GPU)

| Kịch bản | p95 |
|---|---|
| Baseline (hybrid/cache/reranker tắt) | 10.52s |
| Optimized (hybrid + cache bật, reranker tắt) | 8.30s |
| Optimized + Reranker | 17.37s |

### 5.3 Tăng tốc bằng GPU

Chuyển embedding/reranker sang GPU (CUDA) rút thời gian chạy eval toàn bộ pipeline Hybrid+Reranker từ **2h42m xuống ~21 phút (~7.7x)**. Riêng retrieval các bước: Dense ~3.9x, Hybrid ~2.3x.

### 5.4 Kiểm thử

**165 test pass, 4 skipped** (test skip cần fixture/dữ liệu sinh từ script). Toàn bộ cơ chế đều có test riêng.

---

## Chương 6 — Những giả thuyết tối ưu bị bác bỏ bằng dữ liệu

> Đây là phần thể hiện rõ nhất tinh thần kỹ thuật của dự án: **không giữ một tối ưu chỉ vì nó nghe hợp lý — phải chứng minh bằng số liệu, và sẵn sàng bỏ nếu dữ liệu không ủng hộ.**

### 6.1 — Confidence-gated reranker (BÁC BỎ)

- **Giả thuyết:** chỉ chạy reranker (tốn thời gian) khi dense retrieval "không tự tin" → tiết kiệm latency mà giữ chất lượng.
- **Kết quả đo:** với ngưỡng 0.60, gate **chậm hơn ~4.2 lần** so với luôn-rerank (1254.9s → 5271.7s) mà Recall/MRR **gần như không đổi** (774 vs 775 hit).
- **Root-cause (đã xác minh):** điểm `relevance` của ChromaDB **không phải cosine chuẩn hoá [0,1]** như tên gọi gợi ý, mà là `1 − khoảng_cách_L2`, **có thể âm** (chính xác −0.414 = 1 − √2 với hai vector trực giao). Một ngưỡng cố định 0.60 gần như **không bao giờ đạt** → gate hầu như không bỏ qua được lần rerank nào, lại còn thêm chi phí tính điểm mỗi câu.
- **Bài học thiết kế:** **không đặt ngưỡng cố định lên một thang điểm chưa kiểm chứng miền giá trị thật.** Muốn dùng gate, phải chuẩn hoá điểm về [0,1] trước, hoặc đặt ngưỡng theo **phân vị (percentile)** đo từ dữ liệu thật, thay vì một hằng số chọn bằng trực giác.
- **Quyết định:** giữ `reranker_gate_threshold=None` (luôn rerank khi bật reranker). 🔗 `app/config.py`.

### 6.2 — Dùng LLM lớn hơn (Qwen2.5 14B) (BÁC BỎ)

- **Giả thuyết:** model 14B (lớn gấp đôi 7B) sẽ cho câu trả lời chất lượng cao hơn.
- **Kết quả đo:** 14B **chậm hơn 2.8–4.2 lần** (p95 latency, đo bằng đồng hồ — độc lập hoàn toàn với đánh giá chủ quan) mà **không** cho thấy chất lượng tốt hơn (faithfulness 82.2% vs 83.0%, relevance 3.90 vs 4.02 — chênh lệch nằm trong biên độ nhiễu).
- **Lưu ý phương pháp:** phép đo chất lượng dùng LLM-judge trùng model với một generator → không loại trừ được self-preference bias; nên kết luận chất lượng chỉ đủ nói "**không thấy 14B vượt trội**", không đủ nói "7B tốt hơn". **Bằng chứng quyết định nằm ở latency**, không phụ thuộc judge.
- **Quyết định:** giữ `qwen2.5:7b-instruct` làm mặc định. Trên phần cứng này (VRAM 6GB, 14B chỉ offload được 43% GPU so với 84% của 7B), chi phí tăng 3–4 lần mà không có lợi ích chứng minh được → 14B ghi nhận là thử nghiệm, không khuyến nghị production.

### 6.3 — Persist BM25 ra đĩa (BÁC BỎ vì giải sai vấn đề)

- **Giả thuyết:** lưu BM25 index ra đĩa để đỡ phải build lại.
- **Lý do bác bỏ:** persist chỉ tiết kiệm chi phí **BUILD** (vốn đã rẻ, 3.7s), không giải quyết chi phí **LOOKUP** (nguồn gốc thật của nút cổ chai, do thuật toán linear-scan). Giải đúng cần đổi backend có chỉ mục ngược thật.

### 6.4 — Parent-Document Retriever & migrate sang Qdrant/Milvus (HOÃN, chưa có bằng chứng cần)

- **Lý do:** chưa có bằng chứng thật (ticket/gold-set) cho thấy chunking cắt ngang bảng đang là vấn đề trên dự án này; corpus hiện tại (2k–10k) còn xa ngưỡng cần vector DB chuyên dụng. **Không thêm độ phức tạp khi chưa chứng minh được nhu cầu.**

---

## Chương 7 — Hạn chế và hướng phát triển

### 7.1 Hạn chế đã biết (ghi nhận trung thực)

- **Không có auth/RBAC** — dự án cá nhân/demo, không phải production.
- **Đánh giá chất lượng câu trả lời** mới ở mức RAGAS-lite qua LLM-judge local, và judge trùng model với một generator → **self-preference bias** không loại trừ được; chỉ dùng tham khảo.
- **Prompt injection guard** là phòng thủ theo pattern, **có thể bị vượt qua** bằng diễn đạt khéo léo.
- **BM25 (`rank_bm25`)** quét tuyến tính, không có inverted index → chi phí lookup super-linear; cần đổi backend nếu vượt 10k văn bản.
- **Cache (BM25 index + semantic cache) nằm trong RAM** của tiến trình server → chạy nhiều replica thì mỗi replica có cache riêng, cần chuyển ra Redis; `POST /admin/reindex` hiện chỉ làm mới đúng replica được gọi.
- **Việc còn lại đã ghi nhận:** MinHash/LSH cho dedup gần-giống (Case 8 bước 3); Case 10 chưa bắt được diễn đạt đồng nghĩa; các ngưỡng similarity chưa tune trên embedding thật; hiện tượng Hybrid+Reranker nhanh hơn ở corpus 10k so với 2k chưa root-cause.

### 7.2 Hướng phát triển

1. Đổi BM25 sang backend có chỉ mục ngược thật (Elasticsearch / `bm25s`) khi corpus scale lớn.
2. Chuyển cache ra Redis để hỗ trợ nhiều replica.
3. Đánh giá chất lượng với judge độc lập (model thứ 3) và cỡ mẫu lớn hơn.
4. Bổ sung auth/RBAC nếu đưa vào môi trường nhiều người dùng.
5. Tune các ngưỡng similarity trên embedding thật; hoàn thiện dedup gần-giống.

---

## Chương 8 — Kết luận và bài học rút ra

### 8.1 Kết luận

Dự án đã xây dựng thành công một RAG chatbot hỏi–đáp tài liệu **chạy hoàn toàn local**, đạt **Recall@4 = 97.7% / MRR = 0.906** (corpus 2k) và **93.3% / 0.843** (corpus 10k) trên benchmark thật, với đầy đủ pipeline xử lý dữ liệu đầu vào thực tế, bảo mật cơ bản (chống injection + PII), và tối ưu phục vụ (hybrid search, semantic cache, streaming, GPU).

### 8.2 Những bài học kỹ thuật quan trọng nhất

1. **Để dữ liệu quyết định, không để trực giác quyết định.** Hai tối ưu "nghe rất hợp lý" (gated reranker, LLM 14B) đều bị **bác bỏ bằng số liệu đo thật** — và việc bỏ chúng làm hệ thống **đơn giản hơn mà không mất chất lượng**. Thêm độ phức tạp phải chứng minh được lợi ích.

2. **Nhiều lỗi gốc rễ (root-cause) đến từ chi tiết ngầm định.** Recall 61.1% do gõ không dấu; crash native do load lại model; gate thất bại do "relevance score" không phải cosine [0,1]. Điểm chung: **luôn kiểm chứng giả định về dữ liệu/thư viện**, đừng tin tên gọi.

3. **Rule-based trước, AI sau.** Ưu tiên giải pháp rẻ, minh bạch, kiểm chứng được; chỉ dùng embedding/AI khi thật sự cần.

4. **Đo lường cũng cần kỷ luật như code.** Test phải độc lập môi trường; phép đo phải cô lập biến; phải đối chiếu chéo dữ liệu với nhãn đánh giá; phải thừa nhận thẳng thắn hạn chế của phép đo (self-preference bias).

5. **Phần lớn công sức triển khai thật nằm ở môi trường**, không phải thuật toán (CUDA, mã hoá ký tự, DLL hệ thống, WSL2) — tài liệu hoá đầy đủ để tái lập.

6. **Trung thực với hạn chế.** Báo cáo ghi rõ những gì chưa làm, chưa đo, chưa root-cause — một hệ thống đáng tin là hệ thống biết rõ ranh giới của chính nó.

---

## Tài liệu tham chiếu nội bộ

Báo cáo này tổng hợp từ các tài liệu kỹ thuật gốc của dự án:

- `docs/engineering/reports/case-studies/` — 11 case study xử lý dữ liệu đầu vào (mỗi case có phân tích + code + test).
- `docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md` — tối ưu retrieval/serving, lỗi #1–#8.
- `docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md` — benchmark GPU, scale corpus, so sánh 7B/14B, root-cause BM25, các giả thuyết bị bác bỏ.
- `docs/engineering/reports/technical-reports/risk-assessment-report.md` — đánh giá rủi ro bảo mật.
- `README.md` — tổng quan, kết quả đo, cách chạy.

Tài liệu học kèm theo (cùng thư mục `docs/learning/`):
- [`01-huong-dan-hoc-rag-chatbot.md`](01-huong-dan-hoc-rag-chatbot.md) — hướng dẫn học từ đầu cho người mới.
- [`02-tu-dien-thuat-ngu.md`](02-tu-dien-thuat-ngu.md) — từ điển thuật ngữ.

---

*Hết báo cáo.*
