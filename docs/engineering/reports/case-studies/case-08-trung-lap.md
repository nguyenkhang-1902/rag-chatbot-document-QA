[← Về index](index.md)

# Case 8: Dữ liệu bị trùng lặp

**Vấn đề:** nội dung trùng lặp (toàn phần hoặc gần giống) làm loãng embedding, relevance scoring không đáng tin; nếu bản lỗi lặp lại nhiều lần có thể khiến hệ thống "ngộ nhận" thông tin sai là nhất quán.

**Phương án phổ biến nhất (rẻ → tốn hơn):**

1. **Exact-duplicate qua hash** — hash toàn văn bản (hoặc từng chunk) sau khi clean, so trùng hash trước khi ingest, loại bỏ bản trùng 100% gần như miễn phí.
2. **Near-duplicate qua MinHash + LSH** — bắt các bản gần giống (sửa nhỏ, khác version chút ít) mà hash tuyệt đối không bắt được; hoạt động trên surface text, không cần embedding.
3. **Semantic near-dup qua embedding similarity** — dùng khi 2 văn bản diễn đạt khác nhau nhưng cùng nội dung; tốn hơn vì cần tính embedding + so cosine similarity theo cặp.

**Áp dụng cho project này:** bước 1 (exact hash) bắt buộc, rẻ nhất, làm trước tiên. Bước 3 (semantic near-dup qua embedding) hoá ra **rẻ hơn dự kiến ban đầu** — vì embedding đã bắt buộc phải tính để ingest, tận dụng lại là gần như miễn phí, không cần đợi corpus lớn mới làm (xem phần implement bên dưới). Bước 2 (MinHash/LSH bề mặt) vẫn để dành cho quy mô lớn hơn.

**Nguồn:**
- [Byte-Exact Deduplication in RAG: A Three-Regime Empirical Analysis](https://arxiv.org/html/2605.09611v1)
- [MinHash LSH in Milvus: The Secret Weapon for Fighting Duplicates](https://milvus.io/blog/minhash-lsh-in-milvus-the-secret-weapon-for-fighting-duplicates-in-llm-training-data.md)
- [10 Systems That Duplicate Content and Cause Errors in RAG Systems — Shelf.io](https://shelf.io/blog/10-ways-duplicate-content-can-cause-errors-in-rag-systems/)

## Đã implement thật — `app/dedup.py` (2 trong 3 tầng)

Khác với [case 03](case-03-sai-thu-muc.md)/[case 11](case-11-content-conflict-detection.md) (vùng xám, chỉ flag cho người review), cả 2 tầng dưới đây đều là quyết định **chắc chắn, không có vùng xám** — nên xử lý **tự động** (loại chunk khỏi lượt embed, không chỉ đánh dấu chờ người xem).

### Tầng 1: exact-hash

- `content_hash(text)`: SHA-256 trên đúng nguyên nội dung chunk (không normalize whitespace — khác 1 ký tự là khác hash).
- `find_exact_duplicates(store, chunks)`: với mỗi chunk sắp ingest, tính hash rồi tra `store.get(where={"content_hash": h})` xem đã có chunk nào cùng hash từ source khác chưa; đồng thời bắt cả trường hợp trùng ngay trong **cùng 1 batch** (2 file mới thêm cùng lúc, nội dung y hệt nhau). Chunk giữ lại được gắn thêm metadata `content_hash` để lần ingest sau tra cứu tiếp được.

### Tầng 2: semantic near-dup qua embedding (KHÔNG dùng LLM)

Bắt trường hợp **diễn đạt lại** (chữ khác, ý gần như giống hệt) — exact-hash không bắt được vì chuỗi ký tự khác nhau hoàn toàn dù nghĩa giống.

- `find_semantic_duplicates(store, chunks, embeddings, threshold=0.97)`: với mỗi chunk (đã qua tầng 1), tính embedding rồi so cosine similarity với (a) các chunk **đã giữ lại trong chính batch đang ingest** (chưa kịp vào store — vd 2 file mới cùng lúc diễn đạt lại nhau) và (b) các chunk source khác **đã có trong store** (qua `store.similarity_search` lấy candidate rồi tính cosine thủ công, giống cơ chế [case 11](case-11-content-conflict-detection.md)). Similarity > 0.97 → coi là bản diễn đạt lại, loại khỏi lượt embed.
- Dùng lại đúng embedding model đã dùng để ingest — **không gọi LLM, không tính thêm gì tốn kém** ngoài việc vốn đã bắt buộc phải làm để đưa vào Chroma.
- Ngưỡng 0.97 dùng chung ranh giới với [case 11](case-11-content-conflict-detection.md) (`similarity > 0.97` ở đó chủ động nhường lại cho Case 8, tránh 2 cơ chế chồng chéo).
- **Chi phí thật:** embed lại mỗi chunk 1 lần nữa tại bước check này, ngoài lần Chroma tự embed khi `add_documents` (thư viện `langchain_chroma.Chroma` không có API công khai để nhận embedding tính sẵn — đã kiểm tra source, `add_texts` luôn tự gọi `embed_documents` bên trong). Với model local (BGE-m3, không tính phí theo request), đây là **chi phí CPU nhỏ** (embed thêm 1 lần/chunk), không phải tiền — khác hẳn nếu dùng LLM-as-judge (phải gọi model sinh văn bản cho từng cặp, tốn thời gian + không tái dùng được kết quả embedding).

Cả 2 tầng dùng chung `append_dedup_log(records, log_path)` — ghi vào `.dedup_log.json` (mặc định trong `root_dir`), có field `match_type` (`exact_hash`/`semantic_embedding`) và `similarity` để phân biệt. Đây là **nhật ký** (đã xử lý xong), khác với `flagged_files.json`/`conflict_flags.json` ở case 03/11 (chờ người quyết định).

**Đã wire cả 2 tầng vào `app/ingest.py::ingest()` mặc định** (ngay sau `split_documents`, trước khi embed) — khác case 11 (opt-in) vì đây là quyết định chắc chắn, không cần tune ngưỡng trên dữ liệu thật trước khi bật. Report trả thêm field `chunks_deduplicated`.

**Test (`tests/test_dedup.py`, 10 test + 1 test tích hợp trong `tests/test_ingest.py`, pass hết):** tầng 1 — hash xác định tuyệt đối, chunk trùng bị loại đúng, file tự ingest lại chính nó không bị tính trùng, bắt được trùng ngay trong cùng batch, log không ghi lặp; tầng 2 — dùng vector cố định (giống cách test case 11) để kiểm soát chính xác cosine similarity: cặp diễn đạt lại nhau (similarity dựng sẵn 0.98) → bị loại đúng; cặp similarity 0.9 (vùng case 11) → **không** bị coi là trùng lặp, tránh chồng chéo; cặp không liên quan → giữ nguyên; 2 chunk diễn đạt lại nhau ngay trong cùng batch (chưa từng có trong store) → vẫn bắt được. Test tích hợp: ingest 2 file khác tên cùng nội dung → Chroma chỉ còn đúng 1 chunk.

## Trả lời các câu hỏi cụ thể (2026-07-23)

**Nếu 2 tài liệu giống nhau nhưng nằm ở đoạn/vị trí khác nhau thì sao?** MinHash (tầng bề mặt, xem phần "Còn lại") dựa trên **tập hợp** shingle, không quan tâm thứ tự — đảo đoạn văn không làm giảm Jaccard similarity. Nhưng vấn đề thực tế đáng lo hơn là ở tầng chunk: `RecursiveCharacterTextSplitter` cắt 2 tài liệu khác cấu trúc ra chunk lệch ranh giới (chunk A = câu 1-10, chunk B = câu 3-12 dù cùng 1 đoạn gốc) — hash tuyệt đối miss vì chuỗi ký tự không y hệt. Tầng 2 (semantic embedding) đỡ được phần này vì overlap 90% nội dung vẫn cho cosine similarity rất cao, không cần ranh giới chunk khớp tuyệt đối.

**Chỉ giống 1-2 câu trong 1 đoạn dài thì sao?** Đây là vấn đề độ chi tiết (granularity), chưa xử lý ở cả 2 tầng hiện có: so cosine trên cả chunk (~800 ký tự) thì 1-2 câu trùng chỉ chiếm phần nhỏ trong tổng embedding → similarity tổng thấp, đúng là "không bị coi là trùng" (đúng theo nghĩa 2 chunk không phải bản sao của nhau). Muốn bắt kiểu "trùng cục bộ" cần shingling/so sánh ở **cấp câu** thay vì cấp chunk, và dùng **overlap coefficient** (chia cho tập nhỏ hơn) thay vì Jaccard/cosine toàn chunk — việc này thuộc tầng MinHash/LSH (bề mặt) chưa implement, xem mục "Còn lại".

**Chi phí:** tầng 1 gần như 0 (chỉ hash + tra metadata). Tầng 2 tốn thêm đúng 1 lần embed/chunk (không tránh được do giới hạn API của `langchain_chroma`), vẫn là chi phí CPU cục bộ, không phải tiền. Tầng bề mặt (MinHash/LSH) nếu làm ở cấp câu: số đơn vị cần hash tăng (30 tài liệu × ~50 câu ≈ 1500 đơn vị) nhưng vẫn chỉ là hash thuần, không tốn embedding/LLM — chi phí thật nằm ở công sức tune ngưỡng và xử lý false positive (câu ngắn, chung chung dễ trùng ngẫu nhiên), không phải compute.

**Ngữ nghĩa giống nhưng khác ký tự (diễn đạt lại) — có cần LLM-as-judge không?** **Không cần** — đây chính là tầng 2 đã implement. Cosine similarity trên embedding đã có sẵn (không tốn thêm chi phí model) là đủ để bắt "giống nghĩa, khác chữ" ở ngưỡng cao (>0.97). LLM-as-judge chỉ cần thiết khi similarity nằm ở vùng mơ hồ mà cả hash lẫn ngưỡng embedding đều không quyết được — và như đã chốt ở [case 06](case-06-dinh-dang-kem-cho-llm.md), chi phí đó (thời gian + độ tin cậy phán đoán chủ quan không kiểm chứng lại được) không đáng so với lợi ích ở quy mô dự án này. Nên phần "giống ngữ nghĩa, khác ký tự" **không phải việc còn thiếu cần LLM** — nó đã được giải quyết bằng embedding, không cần LLM.

## Còn lại (chưa implement)

**Tầng bề mặt — MinHash/LSH:** bắt các bản "gần giống" theo n-gram/shingle (không dùng embedding) — hữu ích khi cần soi ở cấp câu (xem câu trả lời "chỉ giống 1-2 câu" ở trên) hoặc khi muốn tránh chi phí embedding hoàn toàn cho việc lọc sơ bộ trước khi đưa vào tầng 2. Để dành cho khi corpus lớn hơn nhiều bậc.

**Trạng thái:** **tầng 1 (exact-hash) và tầng 2 (semantic embedding) đã implement + test pass thật**. Tầng bề mặt (MinHash/LSH) **chưa implement**.

---
[← Về index](index.md)
