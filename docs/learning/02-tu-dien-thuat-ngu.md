# 📚 Từ điển thuật ngữ — RAG Chatbot Document QA

> Từ điển tra cứu các thuật ngữ AI / ML / LLM / RAG dùng trong dự án này. Mỗi mục gồm: **thuật ngữ (viết tắt)** → **giải thích dễ hiểu** → **liên hệ trong dự án** (dùng ở đâu, file nào).
>
> Đọc kèm [`01-huong-dan-hoc-rag-chatbot.md`](01-huong-dan-hoc-rag-chatbot.md). Dấu 🔗 chỉ file mã nguồn liên quan.

## Cách dùng

Tra nhanh theo nhóm:
- [A. Nền tảng AI / ML / LLM](#a-nền-tảng-ai--ml--llm)
- [B. Khái niệm RAG](#b-khái-niệm-rag)
- [C. Embedding & Vector](#c-embedding--vector)
- [D. Tìm kiếm & Truy hồi (Retrieval)](#d-tìm-kiếm--truy-hồi-retrieval)
- [E. Thước đo & Đánh giá (Evaluation)](#e-thước-đo--đánh-giá-evaluation)
- [F. Hiệu năng & Phục vụ (Serving)](#f-hiệu-năng--phục-vụ-serving)
- [G. Bảo mật & Chất lượng dữ liệu](#g-bảo-mật--chất-lượng-dữ-liệu)
- [H. Công nghệ & Công cụ](#h-công-nghệ--công-cụ)
- [I. Kỹ thuật lập trình / vận hành trong dự án](#i-kỹ-thuật-lập-trình--vận-hành-trong-dự-án)

---

## A. Nền tảng AI / ML / LLM

**AI (Artificial Intelligence — Trí tuệ nhân tạo)**
Lĩnh vực làm cho máy tính thực hiện việc thường cần trí thông minh của con người (hiểu ngôn ngữ, nhận dạng ảnh...). Là khái niệm rộng nhất, bao trùm ML và DL.

**ML (Machine Learning — Học máy)**
Nhánh của AI, trong đó máy **tự học quy luật từ dữ liệu** thay vì được lập trình cứng từng luật. Ví dụ: đưa cho máy nhiều email spam/không-spam để nó tự học cách phân biệt.

**DL (Deep Learning — Học sâu)**
Nhánh của ML dùng **mạng nơ-ron nhiều tầng**. Là công nghệ nền của mọi model trong dự án này (LLM, embedding, reranker).

**Model (Mô hình)**
Kết quả của quá trình học — một "bộ tham số" đã học xong, có thể đưa dữ liệu mới vào để lấy dự đoán. Trong dự án: model LLM (Qwen2.5), model embedding (bge-m3), model reranker (bge-reranker-v2-m3).

**LLM (Large Language Model — Mô hình ngôn ngữ lớn)**
Model học sâu được huấn luyện trên lượng văn bản khổng lồ, biết dự đoán/sinh chữ tiếp theo → viết văn, trả lời, tóm tắt. 🔗 Dự án dùng **Qwen2.5** chạy qua Ollama (`app/chain.py::get_llm`).

**Token**
Đơn vị nhỏ của văn bản mà model xử lý (một từ, phần từ, hoặc dấu câu). Mọi giới hạn độ dài của LLM đều tính bằng token. Ví dụ "onboarding" ≈ 3 token.

**Context window (Cửa sổ ngữ cảnh)**
Lượng token tối đa LLM có thể "đọc vào" một lần. Vì có hạn nên không thể nhét cả nghìn trang → phải dùng RAG để chỉ đưa vài đoạn liên quan. 🔗 `ollama_num_ctx` trong `app/config.py` (mặc định 4096).

**Prompt**
Đoạn văn bản hướng dẫn ta đưa cho LLM để nó biết phải làm gì. 🔗 Xem biến `PROMPT` trong `app/chain.py`.

**Prompt template (Khuôn prompt)**
Prompt có sẵn "chỗ trống" để điền động (ví dụ `{context}`, `{question}`). 🔗 `ChatPromptTemplate.from_template(...)` trong `app/chain.py`.

**Inference (Suy luận)**
Quá trình dùng model đã huấn luyện để tạo ra kết quả từ dữ liệu mới (LLM sinh câu trả lời, embedding biến chữ thành vector). Đối lập với *training* (huấn luyện).

**Fine-tuning (Tinh chỉnh)**
Huấn luyện lại một model có sẵn trên dữ liệu chuyên biệt. Dự án **không** dùng fine-tuning — dùng RAG thay thế (rẻ hơn, cập nhật nhanh hơn).

---

## B. Khái niệm RAG

**RAG (Retrieval-Augmented Generation — Sinh có tăng cường bằng truy hồi)**
Kỹ thuật: tìm đoạn tài liệu liên quan (Retrieval) → đưa cho LLM đọc (Augmented) → LLM viết câu trả lời (Generation). Giống "thi mở sách, giở sẵn đúng trang". Là kiến trúc trung tâm của cả dự án.

**Retrieval (Truy hồi)**
Bước đi tìm những chunk tài liệu liên quan nhất đến câu hỏi. 🔗 `app/hybrid_retriever.py`.

**Generation (Sinh)**
Bước LLM viết ra câu trả lời dựa trên các chunk tìm được. 🔗 `app/chain.py`.

**Hallucination (Ảo giác / bịa đặt)**
Hiện tượng LLM tự tin đưa ra thông tin **nghe hợp lý nhưng sai/bịa**. RAG + prompt "chỉ dùng thông tin trong tài liệu" là để chống điều này. 🔗 `PROMPT` trong `app/chain.py`.

**Grounding (Bám nguồn)**
Việc buộc câu trả lời phải dựa trên (bám vào) tài liệu thật, có thể truy nguồn. Đối lập với hallucination.

**Citation / Source (Trích dẫn nguồn)**
Chỉ rõ câu trả lời lấy từ file nào. 🔗 `sources` trả về trong `app/chain.py::answer`, và header `X-Sources` trong `app/api.py`.

**Corpus (Kho ngữ liệu)**
Toàn bộ tập tài liệu được nạp vào hệ thống. Dự án đo trên corpus 2.000 và 10.000 văn bản luật thật (benchmark Zalo).

**Chunk (Đoạn) / Chunking (Cắt đoạn)**
Chunk là một mẩu nhỏ được cắt ra từ tài liệu dài; chunking là quá trình cắt. Cắt nhỏ để tìm kiếm chính xác hơn và vừa context window. 🔗 `app/ingest.py`.

**Ingest / Ingestion (Nạp dữ liệu)**
Giai đoạn tiền xử lý: đọc → dọn → cắt chunk → embedding → ghi vào vector store. Chạy trước, offline. 🔗 `app/ingest.py`, lệnh `python -m app.ingest data/raw`.

---

## C. Embedding & Vector

**Embedding (Nhúng)**
Biến một đoạn chữ thành một dãy số (vector) sao cho chữ gần nghĩa → vector gần nhau. Là nền tảng của tìm kiếm theo ngữ nghĩa. 🔗 Model `BAAI/bge-m3`, dùng trong `app/vectorstore.py`.

**Vector (Vector đặc trưng)**
Dãy số biểu diễn ý nghĩa của một đoạn chữ. Ví dụ hình dung: một "toạ độ" trên bản đồ ý nghĩa.

**Vector store / Vector database (Kho vector / CSDL vector)**
Nơi lưu các vector và tìm nhanh những vector gần nhất với vector câu hỏi. 🔗 Dự án dùng **ChromaDB** (`app/vectorstore.py`, dữ liệu ở `chroma_db/`).

**Cosine similarity (Độ tương đồng cosine)**
Cách đo hai vector "giống nhau" tới đâu, thường trong khoảng [−1, 1], càng gần 1 càng giống. Semantic cache dùng ngưỡng > 0.95.

**Relevance score (Điểm liên quan)**
Điểm ChromaDB trả về cho độ liên quan. ⚠️ **Cái bẫy đã gặp:** điểm này **không** phải cosine chuẩn hoá [0,1] mà là `1 − khoảng_cách_L2`, **có thể âm** (ví dụ −0.414 = 1 − √2). Chi tiết ở [`03-bao-cao-trien-khai.md`](03-bao-cao-trien-khai.md).

**Bi-encoder**
Kiểu model mã hoá câu hỏi và tài liệu **riêng rẽ** thành 2 vector rồi so cosine. Nhanh, dùng cho embedding/dense retrieval. Đối lập với cross-encoder.

**Cross-encoder**
Model đọc **câu hỏi và tài liệu cùng một lúc** rồi chấm điểm liên quan → chính xác hơn bi-encoder nhưng chậm hơn nhiều. 🔗 Reranker `BAAI/bge-reranker-v2-m3` trong `app/reranker.py`.

---

## D. Tìm kiếm & Truy hồi (Retrieval)

**Dense retrieval (Truy hồi dày / theo ngữ nghĩa)**
Tìm bằng embedding — mạnh với từ đồng nghĩa, diễn đạt khác nhau. Yếu với từ khoá hiếm chính xác. 🔗 `dense_search` trong `app/hybrid_retriever.py`.

**Sparse retrieval (Truy hồi thưa / theo từ khoá)**
Tìm bằng khớp từ khoá (BM25). Mạnh với từ hiếm chính xác, yếu với đồng nghĩa. "Thưa" vì biểu diễn từ khoá là vector rất nhiều số 0.

**BM25 (Best Matching 25)**
Thuật toán xếp hạng theo từ khoá kinh điển (dựa trên tần suất từ — TF-IDF). 🔗 Thư viện `rank_bm25`, dùng trong `app/hybrid_retriever.py`. ⚠️ Nhược điểm đã đo: `BM25Okapi` quét tuyến tính toàn corpus mỗi lần → chậm dần khi corpus lớn (lookup tăng 8.6x khi corpus tăng 4.86x).

**TF-IDF (Term Frequency – Inverse Document Frequency)**
Ý tưởng nền của BM25: một từ quan trọng nếu xuất hiện nhiều trong 1 tài liệu nhưng hiếm trong toàn corpus.

**Hybrid search (Tìm kiếm lai)**
Kết hợp dense + sparse (BM25) để bù điểm yếu cho nhau. 🔗 `hybrid_search` trong `app/hybrid_retriever.py`. Mặc định **bật** (`USE_HYBRID_SEARCH=true`).

**RRF (Reciprocal Rank Fusion — Hợp nhất theo nghịch đảo thứ hạng)**
Cách gộp nhiều danh sách kết quả **chỉ dựa vào thứ hạng**, không dựa vào điểm thô (vì điểm BM25 và cosine không cùng thang đo). Công thức: `điểm(d) = Σ 1/(60 + thứ_hạng)`. 🔗 `reciprocal_rank_fusion` trong `app/hybrid_retriever.py`. Chuẩn ngành (Cormack et al. 2009).

**Reranker (Bộ xếp hạng lại)**
Bước chấm lại độ liên quan của các ứng viên đã tìm được, bằng cross-encoder → chính xác hơn nhưng chậm. 🔗 `app/reranker.py`. Mặc định **tắt** (`USE_RERANKER=false`) để ưu tiên tốc độ.

**Top-k**
Số kết quả tốt nhất giữ lại. 🔗 `retriever_top_k=4` (số chunk cuối đưa vào LLM), `hybrid_fetch_k=20` (số ứng viên lấy từ mỗi nhánh trước khi hợp nhất) trong `app/config.py`.

**Confidence gate (Cổng theo độ tự tin)**
Cơ chế: chỉ chạy reranker (tốn thời gian) khi dense retrieval "không chắc chắn". 🔗 `reranker_gate_threshold` trong `app/config.py`. ⚠️ Đã thử và **bỏ** — dữ liệu thật cho thấy chậm hơn 4.2x mà không cải thiện (do cái bẫy "relevance score có thể âm"). Xem [`03-bao-cao-trien-khai.md`](03-bao-cao-trien-khai.md).

**HNSW (Hierarchical Navigable Small World)**
Cấu trúc chỉ mục ChromaDB dùng để tìm vector gần nhất **cực nhanh** (gần như không chậm đi khi corpus lớn). Ngược với BM25 (quét tuyến tính).

**ANN (Approximate Nearest Neighbor — Láng giềng gần nhất xấp xỉ)**
Kỹ thuật tìm vector gần nhất "xấp xỉ" (đủ tốt, cực nhanh) thay vì chính xác tuyệt đối (chậm). HNSW là một dạng ANN.

**Inverted index (Chỉ mục ngược)**
Cấu trúc dữ liệu ánh xạ "từ khoá → danh sách tài liệu chứa nó" giúp tìm từ khoá nhanh. `rank_bm25` **không có** cái này → là nút cổ chai khi scale (khuyến nghị tương lai: đổi sang backend như Elasticsearch / `bm25s`).

---

## E. Thước đo & Đánh giá (Evaluation)

**Recall@k (Độ bao phủ ở top k)**
Tỉ lệ câu hỏi mà tài liệu đúng **nằm trong top k** kết quả tìm được. Dự án đo Recall@4. Ví dụ: Hybrid+Reranker đạt **97.7%** (corpus 2k) — tức 97.7% câu hỏi có tài liệu đúng trong top 4.

**MRR (Mean Reciprocal Rank — Trung bình nghịch đảo thứ hạng)**
Trung bình của `1/thứ_hạng_kết_quả_đúng_đầu_tiên`. Kết quả đúng đứng càng cao → MRR càng gần 1. Đo cả "có tìm được không" lẫn "đứng thứ mấy". Dự án đạt MRR tới **0.906**.

**Gold set / Ground truth (Bộ chuẩn / Nhãn vàng)**
Bộ câu hỏi kèm đáp án đúng đã biết trước, dùng làm "thước" để đo hệ thống. 🔗 `gold_set_zalo.json`, benchmark Zalo AI Challenge 2021.

**Benchmark (Đo chuẩn)**
Đo hệ thống trên bộ dữ liệu chuẩn công khai để có số liệu khách quan. 🔗 Dự án dùng benchmark **Zalo AI Challenge 2021 — Legal Text Retrieval** (793 câu hỏi thật).

**LLM-as-Judge (Dùng LLM làm giám khảo)**
Dùng một LLM để tự động chấm chất lượng câu trả lời của LLM khác. 🔗 `scripts/eval_llm_judge.py`.

**RAGAS / RAGAS-lite**
Bộ khung đánh giá chất lượng hệ RAG. Dự án làm bản "lite" (rút gọn) qua LLM-judge local.

**Faithfulness (Độ trung thành)**
Câu trả lời có **bám sát** context tìm được không (không bịa thêm). Dự án đo được ~83%.

**Answer relevance (Độ liên quan của câu trả lời)**
Câu trả lời có đúng trọng tâm câu hỏi không (thang 1–5). Đo được ~4.0/5.

**Self-preference bias (Thiên kiến tự ưu ái)**
Hiện tượng LLM chấm điểm cao hơn cho output do chính nó sinh ra. ⚠️ Là **hạn chế đã nêu rõ** của phép đo LLM-judge trong dự án (judge trùng model với 1 trong 2 generator), nên kết quả chỉ để tham khảo.

---

## F. Hiệu năng & Phục vụ (Serving)

**Latency (Độ trễ)**
Thời gian từ lúc hỏi tới lúc có kết quả. Càng thấp càng tốt.

**p50 / p95 (Phân vị 50 / 95)**
Cách mô tả độ trễ theo phân bố. **p50** = độ trễ trung vị (nửa số câu nhanh hơn). **p95** = 95% số câu nhanh hơn giá trị này (đo "trường hợp xấu"). Dự án báo cáo chủ yếu bằng p95.

**TTFT (Time To First Token — Thời gian tới token đầu tiên)**
Thời gian từ lúc hỏi tới lúc thấy **chữ đầu tiên** hiện ra. Streaming giúp giảm TTFT → cảm giác nhanh hơn. 🔗 `scripts/bench_latency.py`.

**Streaming (Truyền dòng)**
Hiện câu trả lời **dần dần** từng phần thay vì đợi xong hết. 🔗 `prepare_stream_answer` / `stream_answer` trong `app/chain.py`, endpoint `/chat/stream`.

**Semantic cache (Bộ nhớ đệm ngữ nghĩa)**
Lưu câu trả lời và tái dùng khi có câu hỏi **tương đương về ý nghĩa** (không cần giống hệt từng chữ) → bỏ qua toàn bộ retrieval + LLM. 🔗 `app/semantic_cache.py`, ngưỡng cosine 0.95, chỉ nằm trong RAM.

**Cache invalidation (Vô hiệu hoá cache)**
Xoá cache khi dữ liệu nguồn đổi, tránh trả lời theo dữ liệu cũ. 🔗 `clear_semantic_cache` + endpoint `POST /admin/reindex` trong `app/api.py`.

**GPU / CUDA**
GPU là bộ xử lý đồ hoạ, rất giỏi tính toán song song → tăng tốc AI. **CUDA** là nền tảng của NVIDIA để lập trình GPU. 🔗 `app/device.py` tự chọn GPU nếu có, ngược lại CPU. Đo được GPU tăng tốc pipeline Hybrid+Reranker ~7.7x.

**Batch / Batching (Xử lý theo lô)**
Gộp nhiều mục xử lý một lần thay vì từng cái → nhanh hơn nhiều. 🔗 Sửa lỗi ingest chậm bằng cách batch embedding trong `app/dedup.py`.

**Throughput (Thông lượng)**
Số việc xử lý được trong một đơn vị thời gian (ví dụ số câu/giây). Khác với latency (thời gian cho **một** việc).

---

## G. Bảo mật & Chất lượng dữ liệu

**Prompt injection (Tiêm chỉ thị)**
Tấn công nhét chỉ thị độc hại vào input để lừa LLM làm việc ngoài ý muốn.

**Indirect prompt injection (Tiêm chỉ thị gián tiếp)**
Chỉ thị độc được giấu trong **tài liệu** mà hệ thống nạp vào, không phải do người dùng gõ. 🔗 Chống bằng `app/injection_guard.py` (quét lúc ingest) + bọc `<context>` trong prompt (`app/chain.py`).

**OWASP LLM01**
Mục số 1 trong danh sách rủi ro bảo mật hàng đầu cho ứng dụng LLM của OWASP — chính là prompt injection. Dự án tham chiếu chuẩn này.

**PII (Personally Identifiable Information — Thông tin định danh cá nhân)**
Dữ liệu nhận diện một người: email, SĐT, CCCD/CMND. 🔗 `app/pii_guard.py` quét và **che (mask)** trước khi ghi log.

**Masking (Che dữ liệu)**
Thay phần nhạy cảm bằng ký tự `*` (giữ vài ký tự đầu/cuối). Bản thân file log cảnh báo cũng không được chứa PII thô. 🔗 `_mask()` trong `app/pii_guard.py`.

**Dedup / Deduplication (Loại trùng lặp)**
Bỏ các chunk trùng nhau. 🔗 `app/dedup.py` — 2 tầng: **exact-hash** (trùng y hệt) + **semantic embedding** (trùng về ý nghĩa).

**Hash (Băm / Dấu vân tay)**
Biến một đoạn nội dung thành một chuỗi ngắn cố định; nội dung y hệt → hash y hệt → phát hiện trùng nhanh. 🔗 `content_hash` trong `app/dedup.py`.

**MinHash / LSH (Locality-Sensitive Hashing)**
Kỹ thuật phát hiện tài liệu **gần giống** (không hẳn y hệt) ở quy mô lớn. Dự án ghi nhận là **việc còn lại chưa làm** (Case 8 bước 3).

**Metadata (Siêu dữ liệu)**
Thông tin mô tả về tài liệu (phòng ban, đường dẫn, nguồn...), không phải nội dung chính. 🔗 `app/metadata_schema.py`.

**OCR (Optical Character Recognition — Nhận dạng ký tự quang học)**
Trích chữ từ ảnh (ví dụ PDF là ảnh scan). Khái niệm chung, hiện dự án không dùng (dữ liệu thật chỉ `.md`/`.docx`, không có PDF scan ảnh).

**Boilerplate (Nội dung rác lặp lại)**
Phần lặp không mang thông tin: menu, footer, banner cookie. 🔗 `app/text_cleaner.py` loại bỏ.

**Stale data (Dữ liệu cũ / lỗi thời)**
Dữ liệu đã hết đúng nhưng vẫn nằm trong hệ thống. Chống bằng incremental ingest + xoá cache khi cập nhật.

**Conflict detection (Phát hiện mâu thuẫn)**
Cảnh báo khi 2 tài liệu nói ngược nhau. 🔗 `app/conflict_detection.py`.

---

## H. Công nghệ & Công cụ

**LangChain**
Thư viện "khung điều phối" để lắp ghép các bước RAG (retriever, prompt, LLM) thành pipeline. 🔗 Dùng khắp `app/chain.py`.

**LCEL (LangChain Expression Language)**
Cách viết chain của LangChain bằng toán tử `|` (giống ghép ống). 🔗 `build_chain` trong `app/chain.py`.

**Runnable**
Đơn vị cơ bản trong LCEL — thứ có thể "chạy" (`.invoke()`). Ví dụ `RunnableLambda`, `RunnableParallel`, `RunnablePassthrough` trong `app/chain.py`.

**ChromaDB (Chroma)**
Vector store nhúng, lưu ngay trên đĩa, không cần server riêng. 🔗 `app/vectorstore.py`, dữ liệu ở `chroma_db/`.

**Ollama**
Phần mềm chạy LLM ngay trên máy cá nhân (local). Chạy native trên host, không trong Docker. 🔗 `app/chain.py::get_llm`, lệnh `ollama pull qwen2.5:7b-instruct`.

**Qwen2.5**
Họ LLM mã nguồn mở (Alibaba). Dự án dùng bản `7b-instruct` (mặc định) hoặc `3b-instruct` (máy yếu). "instruct" = đã tinh chỉnh để nghe theo chỉ thị.

**BAAI/bge-m3**
Model embedding đa ngôn ngữ (giỏi tiếng Việt + Anh) của BAAI. 🔗 `embedding_model` trong `app/config.py`.

**BAAI/bge-reranker-v2-m3**
Model reranker (cross-encoder) của BAAI. 🔗 `reranker_model` trong `app/config.py`.

**FastAPI**
Framework web Python để tạo API (backend). 🔗 `app/api.py` (`/chat`, `/chat/stream`, `/health`, `/admin/reindex`).

**Streamlit**
Framework tạo giao diện web nhanh bằng Python. Là mặt tiền chat, gọi FastAPI qua `API_URL`.

**Docker / Docker Compose**
Docker đóng gói ứng dụng vào "container" để chạy giống nhau mọi nơi; Docker Compose điều phối nhiều container. 🔗 `docker-compose.yml` (chạy `api` + `ui`; Ollama chạy ngoài trên host).

**Endpoint**
Một "địa chỉ" của API để gọi tới, ví dụ `POST /chat`. 🔗 Định nghĩa trong `app/api.py`.

**Tesseract OCR**
Công cụ OCR mã nguồn mở, dùng cho PDF scan ảnh. Hiện dự án không dùng (không có dependency này nữa).

---

## I. Kỹ thuật lập trình / vận hành trong dự án

**Pipeline (Dây chuyền xử lý)**
Chuỗi các bước nối tiếp, output bước này là input bước sau. 🔗 Pipeline ingest trong `app/ingest.py`.

**Singleton / Module-level cache (Bộ nhớ đệm cấp module)**
Giữ **một** bản dùng chung của thứ tốn công tạo (model, index) cho cả tiến trình, tránh tạo lại mỗi request. 🔗 `_bm25_corpus_cache`, `_reranker_cache`, `_semantic_cache_holder` trong `app/chain.py`; cache embeddings trong `app/vectorstore.py`. ⚠️ Từng gây crash native trên Windows khi thiếu (load lại bge-m3 mỗi request).

**Lazy loading (Tải lười)**
Chỉ tải/tính khi thật sự cần dùng lần đầu, không tải sẵn. 🔗 Reranker chỉ nạp CrossEncoder ở lần `rerank()` đầu tiên.

**Fallback (Phương án dự phòng)**
Khi cách chính không dùng được thì tự chuyển sang cách đơn giản hơn thay vì crash. 🔗 Hybrid thất bại → tự lùi về dense-only trong `app/chain.py::get_retriever`.

**Graceful failure (Hỏng có kiểm soát)**
Gặp lỗi một phần thì báo/bỏ qua phần đó, không sập cả hệ thống. 🔗 `app/ingestion_log.py` (tài liệu lỗi vẫn ghi log, không dừng cả mẻ ingest).

**Incremental ingest (Nạp tăng dần)**
Chỉ nạp thêm phần mới/đổi thay vì nạp lại toàn bộ. Nền tảng cho việc cập nhật tài liệu và chống dữ liệu cũ.

**Reindex (Đánh chỉ mục lại)**
Làm mới chỉ mục tìm kiếm sau khi dữ liệu đổi. 🔗 Endpoint `POST /admin/reindex` (làm mới BM25 + xoá semantic cache).

**Fixture / Monkeypatch (trong test)**
Công cụ của khung test `pytest`: *fixture* chuẩn bị dữ liệu/trạng thái cho test; *monkeypatch* tạm thay đổi hành vi (ví dụ ép `use_reranker=False`) trong lúc test. 🔗 Xuất hiện trong `tests/`.

**Access violation (0xC0000005)**
Mã lỗi crash bộ nhớ native trên Windows. ⚠️ Đã gặp khi load lại model bge-m3 mỗi request; sửa bằng cache model. Xem [`03-bao-cao-trien-khai.md`](03-bao-cao-trien-khai.md).

---

> 👉 Tra xong thuật ngữ? Đọc tiếp [`03-bao-cao-trien-khai.md`](03-bao-cao-trien-khai.md) để xem các thuật ngữ này xuất hiện trong bối cảnh giải quyết trở ngại thật.
