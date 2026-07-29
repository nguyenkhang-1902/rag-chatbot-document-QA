from unittest.mock import patch

from langchain_core.documents import Document

from app.reranker import Reranker


class _FakeCrossEncoder:
    """Gia lap sentence_transformers.CrossEncoder.predict() - tra ve diem
    CAO cho cap co tu khoa trung, THAP cho cap khong lien quan. Chi de test
    Reranker.rerank() ghep noi dung, sap xep, cat top_k DUNG - KHONG chung
    minh chat luong rerank that (can model that, xem docstring app/reranker.py)."""

    def predict(self, pairs):
        scores = []
        for query, content in pairs:
            query_words = set(query.lower().split())
            content_words = set(content.lower().split())
            scores.append(float(len(query_words & content_words)))
        return scores


def _make_reranker_with_fake_model():
    reranker = Reranker()
    reranker._model = _FakeCrossEncoder()
    return reranker


def test_rerank_orders_by_score_descending():
    docs = [
        Document(page_content="hoàn toàn không liên quan chủ đề khác"),
        Document(page_content="nghỉ phép năm 12 ngày mỗi năm"),
        Document(page_content="quy trình duyệt chi phí công tác"),
    ]
    reranker = _make_reranker_with_fake_model()

    result = reranker.rerank("nghỉ phép năm", docs, top_k=2)

    assert result[0].page_content == "nghỉ phép năm 12 ngày mỗi năm"
    assert len(result) == 2


def test_rerank_empty_documents_returns_empty_without_loading_model():
    reranker = Reranker()  # KHONG gan _model gia - neu code co goi _get_model() se raise vi khong co torch/model that trong sandbox
    result = reranker.rerank("bất kỳ câu hỏi nào", [], top_k=5)
    assert result == []


def test_rerank_top_k_larger_than_documents_returns_all():
    docs = [Document(page_content="nghỉ phép năm")]
    reranker = _make_reranker_with_fake_model()

    result = reranker.rerank("nghỉ phép năm", docs, top_k=5)

    assert len(result) == 1


def test_get_model_loads_cross_encoder_on_resolved_device():
    reranker = Reranker()
    with patch("sentence_transformers.CrossEncoder") as MockCrossEncoder, \
         patch("app.device.resolve_device", return_value="cuda"):
        reranker._get_model()
        MockCrossEncoder.assert_called_once_with(reranker.model_name, device="cuda")
