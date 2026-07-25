[← Về index](index.md)

# Case 9: Nhầm với dữ liệu cũ (stale)

**Vấn đề:** similarity score không phản ánh độ mới — tài liệu cũ vẫn được trả về với confidence cao dù đã có bản mới, không có tín hiệu lỗi nào (ví dụ thực tế đã ghi trong risk-assessment gốc: retriever trả tài liệu lãi suất cũ similarity 0.92, cao hơn cả tài liệu đúng 0.87).

**Phương án phổ biến nhất (pattern 3 lớp ghi nhận cho 2026):**

1. **Timestamp tại ingest** — mọi chunk có `created_at`/`updated_at`, cho phép retrieval filter/boost theo độ mới.
2. **TTL theo loại tài liệu** — định nghĩa hạn dùng rõ ràng theo category (vd chính sách 6 tháng, tài liệu kỹ thuật 2 tuần, tài liệu định hướng 2 năm) và enforce tự động re-ingest trước khi hết hạn, không phụ thuộc việc con người nhớ chạy lại.
3. **Re-rank/down-weight theo tuổi tài liệu** tại thời điểm retrieval — không chỉ dựa thuần similarity score.
4. **Freshness monitoring trong eval pipeline** — theo dõi % chunk retrieved vượt ngưỡng tuổi cho phép theo từng category, test cả bản cũ/mới trong cùng eval set để phát hiện regression.

**Áp dụng cho project này:** bước 1 (timestamp) gần như miễn phí, nên làm cùng lúc với schema metadata ở [case 02](case-02-thieu-metadata.md). Bước 2 (TTL theo category) áp dụng thuận lợi vì đã phân loại sẵn theo phòng ban (hr/legal/finance/engineering) — mỗi phòng ban gán TTL khác nhau tuỳ tính chất tài liệu. Bước 3-4 để triển khai sau khi có eval pipeline ổn định hơn.

**Nguồn:**
- [The RAG Freshness Problem: How Stale Embeddings Silently Wreck Retrieval Quality](https://tianpan.co/blog/2026-04-10-rag-freshness-problem-stale-embeddings-silent-failure)
- [Data freshness rot as the silent failure mode in production RAG systems — Glen Rhodes](https://glenrhodes.com/data-freshness-rot-as-the-silent-failure-mode-in-production-rag-systems-and-treating-document-shelf-life-as-a-first-class-reliability-concern/)
- [RAG Architecture in 2026: How to Keep Retrieval Actually Fresh](https://medium.com/real-time-data-evolution/rag-architecture-in-2026-how-to-keep-retrieval-actually-fresh-3a9bae9ec8f9)

## Liên quan tới incremental ingest đã implement ([case 04](case-04-volume-lon.md))

Incremental ingest (`app/ingest.py`, đã implement + test pass) giải quyết đúng phần "re-ingest khi dữ liệu đổi" của bước 2 — khi file thay đổi, hệ thống tự xoá chunk cũ + ingest bản mới, không cần con người nhớ chạy lại. Còn thiếu: field `created_at`/`updated_at` chính thức trong metadata (bước 1) và TTL theo category (bước 2 phần còn lại) — 2 phần này vẫn ở mức thống nhất hướng, chưa code.

**Trạng thái:** bước 1 (timestamp) và bước 2 phần TTL — chưa implement. Phần "tự động re-ingest khi file đổi" đã có sẵn qua incremental ingest ở case 04.

---
[← Về index](index.md)
