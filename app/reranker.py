"""
Reranker: buoc rerank SAU khi hybrid_search (hoac dense-only) da tra ve 1
tap ung vien (fetch_k lon hon k mong muon), dung cross-encoder (vd
BAAI/bge-reranker-v2-m3) de cham diem lai TUNG CAP (query, chunk) rieng
biet - chinh xac hon bi-encoder (embed roi so cosine) vi model doc CA
query lan chunk CUNG LUC thay vi encode rieng roi so khoang cach trong
khong gian vector, nhung DAT HON (phai chay model cho tung cap, khong the
cache truoc nhu embedding) - vi vay CHI ap dung sau khi da loc con vai
chuc ung vien qua hybrid_search, KHONG ap dung truc tiep cho toan bo
corpus (se qua cham o quy mo lon).

KHONG CHAY DUOC TRONG SANDBOX VERIFY NAY: can `torch` (khong cai trong moi
truong nay - qua nang, da xac dinh tu dau du an khi quyet dinh dung
FakeEmbeddings cho test) VA tai model tu huggingface.co (da xac minh BI
CHAN qua allowlist proxy cua sandbox - curl tra ve "403 tu proxy sau
CONNECT" khi thu ket noi huggingface.co truc tiep). Code duoi day dung
that khi chay tren MAY NGUOI DUNG (co torch + mang that). Trong sandbox,
chi verify duoc INTERFACE/LUONG DU LIEU qua _FakeCrossEncoder trong test -
KHONG chung minh chat luong rerank that (can dataset that + model that,
xem scripts/quality_fixtures/eval_large_doc_recall.py).
"""
from __future__ import annotations

from langchain_core.documents import Document

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class Reranker:
    """Wrap sentence_transformers.CrossEncoder. Lazy-load model (chi tai
    lan dau goi rerank(), khong tai ngay luc khoi tao) - de import module
    nay KHONG bat buoc phai co torch cai san neu tinh nang rerank dang tat
    (settings.use_reranker=False)."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # import cham, can torch - chi import khi thuc su dung

            from app.device import resolve_device

            self._model = CrossEncoder(self.model_name, device=resolve_device())
        return self._model

    def rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        """Cham diem lai tung (query, chunk) bang cross-encoder, tra ve
        top_k Document sap theo diem giam dan. documents rong -> tra ve
        rong ngay, KHONG tai model (tranh tai model khong can thiet)."""
        if not documents:
            return []
        model = self._get_model()
        pairs = [(query, doc.page_content) for doc in documents]
        scores = model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
        return [doc for doc, _score in ranked[:top_k]]
