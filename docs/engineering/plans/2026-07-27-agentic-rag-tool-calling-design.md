# Thiết kế: Agentic RAG + Tool Calling (mở rộng)

Ngày: 2026-07-27.

## 1. Bối cảnh & mục tiêu

RAG chatbot hiện tại (`app/chain.py`) là 1 luồng đơn (single-pass): retrieve → (rerank) → generate, đã đo benchmark kỹ (xem `retrieval-serving-optimization-report.md` và kế hoạch `2026-07-27-hardware-upgrade-benchmark-design.md` đang thực hiện). Mục tiêu spec này: thêm 1 lớp **agent** có khả năng tự quyết định gọi tool (retrieval nội bộ, web search, truy vấn metadata) và tự đánh giá/re-query khi kết quả chưa đủ tin cậy — vừa phục vụ CV/phỏng vấn AI Engineer, vừa là bài tập kỹ thuật thực tế (không phải yêu cầu nghiệp vụ có sẵn).

**Thời điểm:** làm sau khi kế hoạch benchmark phần cứng (2026-07-27) hoàn tất — không tranh chấp thời gian/tài nguyên máy với việc ingest 10k tài liệu đang chạy.

**Ràng buộc cứng:** 100% local/free — không dùng API trả phí (kể cả cho web search).

## 2. Phạm vi

**Trong phạm vi:**
- Agent dùng LangGraph (`StateGraph`, vòng lặp `agent ⇄ tools` kiểu ReAct), chạy trên LLM local qua Ollama (Qwen2.5, đã hỗ trợ tool-calling).
- 3 tool: `rag_search` (wrap hybrid retriever + reranker hiện có), `web_search` (DuckDuckGo qua `duckduckgo-search`, free/no-key), truy vấn metadata Chroma (tách nhỏ: `list_documents_by_department`, `list_recently_updated_documents`, `list_flagged_documents`).
- Self-correct: agent dùng confidence score từ `dense_search_with_scores()` (đã có trong `app/hybrid_retriever.py` từ kế hoạch benchmark) để quyết định reformulate + gọi lại `rag_search`, hoặc chuyển sang `web_search`.
- Endpoint mới `/agent/chat` (và `/agent/chat/stream` nếu khả thi) — **không sửa** `/chat` hiện có.
- UI: thêm toggle/tab "Agent mode" trong Streamlit gọi endpoint mới.
- Quét injection trên kết quả `web_search` bằng `app/injection_guard.py::find_injection_flags` (tái dùng, không viết mới) trước khi đưa vào context agent.
- Giới hạn số vòng lặp tool-call tối đa (đề xuất 4 lượt/câu hỏi) để chặn loop vô hạn.
- Fallback: nếu agent không tạo được tool call hợp lệ sau vài lần thử, trả lời thường (không agent) thay vì lỗi cứng.
- Test: mock/fake cho cả 3 tool (không gọi mạng thật/Ollama thật trong `pytest`), theo đúng pattern hiện có (`FakeEmbeddings`, mock Chroma...).

**Ngoài phạm vi:**
- Thêm DB có cấu trúc mới (SQLite, v.v.) — đã quyết định qua trao đổi: dữ liệu thật của project chỉ là văn bản, metadata Chroma sẵn có đã đủ để demo structured query, không có nguồn dữ liệu có cấu trúc nào khác tồn tại tự nhiên trong domain này.
- Thay thế `/chat` hiện có — agent là bổ sung, không phải migrate.
- Multi-agent / multi-turn conversation memory phức tạp — 1 agent, 1 lượt hỏi-đáp (có thể lặp nội bộ qua tool), không phải hệ multi-agent orchestration.
- Benchmark P50/P95 chi tiết cho luồng agent — đề xuất làm ở 1 vòng đo riêng sau khi code xong (tái dùng hạ tầng `scripts/bench_latency.py` đã có), không phải mục tiêu chính của spec này.
- Streaming token-by-token cho agent (nếu LangGraph + Ollama streaming phức tạp hơn dự kiến, `/agent/chat` không streaming vẫn chấp nhận được ở bản đầu — không phải yêu cầu cứng).

## 3. Kiến trúc

**Luồng xử lý (1 câu hỏi):**
1. FastAPI nhận request tại `/agent/chat`.
2. LangGraph `agent` node (LLM + system prompt mô tả 3 tool) quyết định: trả lời trực tiếp, hoặc gọi 1+ tool.
3. Nếu gọi tool → `ToolNode` thực thi tool tương ứng → kết quả quay lại `agent` node.
4. Với `rag_search`: agent nhận cả câu trả lời ứng viên lẫn confidence score. Confidence thấp → agent tự quyết định reformulate câu hỏi và gọi lại `rag_search`, hoặc chuyển `web_search` nếu nghi ngờ câu hỏi ngoài phạm vi corpus nội bộ.
5. Với `web_search`: kết quả được quét qua `find_injection_flags()` trước khi đưa vào context — có flag thì đánh dấu rõ trong prompt (không tự động chặn, theo đúng nguyên tắc soft-gate đã dùng xuyên suốt project) để agent/người dùng biết mà cẩn trọng.
6. Vòng lặp dừng khi: agent trả lời cuối cùng, HOẶC chạm giới hạn 4 lượt tool-call (trả lời tốt nhất có được + ghi chú "chưa chắc chắn"), HOẶC agent liên tục không tạo được tool call hợp lệ (fallback về trả lời thường qua `app/chain.py` sẵn có).

**Thành phần code mới:**
- `app/agent_tools.py` — định nghĩa 3 tool (LangChain `@tool` decorator), mỗi tool gọi lại hàm đã có (`hybrid_retriever`, `reranker`, `injection_guard`, Chroma `store.get()`), không viết lại logic retrieval.
- `app/agent_graph.py` — định nghĩa `StateGraph`, node `agent`/`tools`, điều kiện dừng, giới hạn vòng lặp, logic fallback.
- `app/agent_api.py` (hoặc thêm route vào `app/api.py`) — endpoint `/agent/chat`.
- `ui/streamlit_app.py` — thêm toggle gọi `/agent/chat` thay vì `/chat`.

**Không đổi:** `app/chain.py`, `app/hybrid_retriever.py`, `app/reranker.py`, `app/vectorstore.py` — agent tái sử dụng nguyên trạng, chỉ wrap thêm ở lớp tool.

## 4. Rủi ro & mitigation

- **Model local tool-calling không ổn định** (Qwen2.5 qua Ollama hỗ trợ tool-calling nhưng không đảm bảo 100% đúng format, đặc biệt ở model nhỏ) — mitigation: fallback về `/chat` thường sau N lần agent không tạo được tool call hợp lệ; ưu tiên tool schema đơn giản (tách nhỏ `corpus_metadata_query` thành 3 tool cụ thể thay vì 1 tool nhiều tham số) để giảm khả năng model gọi sai.
- **Latency cộng dồn** — agent có thể mất nhiều lượt gọi LLM/câu hỏi, latency chắc chắn cao hơn `/chat` đơn giản. Không coi đây là lỗi, mà là đánh đổi cần đo và tài liệu hoá rõ (như cách project đã làm với reranker) — đo riêng sau khi có code, ngoài phạm vi spec này.
- **Web search là bề mặt injection mới, rủi ro cao hơn tài liệu nội bộ** (tài liệu nội bộ đã qua `injection_guard` lúc ingest; nội dung web thì không) — mitigation: quét `find_injection_flags()` trên kết quả web trước khi đưa vào context, bọc `<context>` như `app/chain.py::PROMPT` đã làm.
- **`duckduckgo-search` là thư viện không chính thức** (không phải API công khai của DuckDuckGo) — có thể bị thay đổi/giới hạn tốc độ bất kỳ lúc nào. Chấp nhận được ở quy mô cá nhân/demo, ghi nhận là giới hạn đã biết (tương tự cách `README.md` đã ghi các giới hạn khác của project).
- **Loop vô hạn** — giới hạn cứng 4 lượt tool-call/câu hỏi.

## 5. Testing

Theo đúng convention hiện tại của project (TDD, test nhẹ dùng fake/mock, không phụ thuộc Ollama/model thật khi chạy `pytest`):
- `tests/test_agent_tools.py` — test từng tool riêng lẻ với fake vectorstore/fake search response.
- `tests/test_agent_graph.py` — test luồng graph với fake LLM (mock tool-call output) cho các case: trả lời thẳng không cần tool, gọi rag_search thành công, confidence thấp → re-query, chạm giới hạn vòng lặp, fallback khi tool-call không hợp lệ.
- `tests/test_agent_api.py` — test endpoint `/agent/chat` với agent graph đã mock.
- Giữ suite hiện tại (155 test) xanh — không sửa code cũ.

## 6. Deliverables

- Code: `app/agent_tools.py`, `app/agent_graph.py`, endpoint `/agent/chat`, toggle UI Streamlit.
- Dependency mới: `langgraph`, `duckduckgo-search` (thêm vào `requirements/base.txt`, pin version theo convention hiện có).
- Test mới cho toàn bộ code trên, suite cũ vẫn xanh.
- Không có báo cáo benchmark riêng trong phạm vi spec này (đề xuất làm ở vòng sau, tái dùng `scripts/bench_latency.py`).
