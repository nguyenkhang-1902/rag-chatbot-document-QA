from unittest.mock import patch

from app.semantic_cache import SemanticCache

# Vector 3 chieu dung sao (cung quy uoc voi test_dedup.py/test_conflict_detection.py)
# de biet truoc chinh xac cosine similarity giua tung cap cau hoi.
_VECTORS = {
    "nghỉ phép bao nhiêu ngày một năm": [1.0, 0.0, 0.0],
    "cho tôi biết số ngày nghỉ phép mỗi năm": [0.98, 0.19899, 0.0],  # paraphrase, cosine ~0.98 - phai HIT
    "quy trình duyệt chi phí công tác": [0.0, 1.0, 0.0],  # khac han chu de - phai MISS
    "chính sách nghỉ phép năm nay có gì mới": [0.9, 0.43589, 0.0],  # lien quan nhung KHONG tuong duong - cosine 0.9, duoi threshold 0.95 - phai MISS
    "a": [0.0, 0.0, 1.0],  # placeholder rieng biet, chi dung cho test FIFO eviction
}


class _FixedVectorEmbeddings:
    def embed_query(self, text):
        return _VECTORS[text]


def _build_cache(**kwargs):
    return SemanticCache(_FixedVectorEmbeddings(), **kwargs)


def test_cache_miss_when_empty():
    cache = _build_cache()
    assert cache.get("nghỉ phép bao nhiêu ngày một năm") is None


def test_cache_hit_on_paraphrased_question_above_threshold():
    cache = _build_cache()
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})

    result = cache.get("cho tôi biết số ngày nghỉ phép mỗi năm")

    assert result == {"answer": "12 ngày"}


def test_cache_miss_on_unrelated_question():
    cache = _build_cache()
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})

    result = cache.get("quy trình duyệt chi phí công tác")

    assert result is None


def test_cache_miss_when_similar_but_below_threshold():
    cache = _build_cache()
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})

    # similarity ~0.9 < threshold mac dinh 0.95 - lien quan nhung khong du
    # tuong duong de tra loi cache (co the la cau hoi khac y that: "co gi
    # MOI" ham y hoi ve THAY DOI, khac voi hoi SO NGAY hien tai).
    result = cache.get("chính sách nghỉ phép năm nay có gì mới")

    assert result is None


def test_put_respects_max_entries_fifo_eviction():
    cache = _build_cache(max_entries=2)
    cache.put("a", {"v": 1})
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"v": 2})
    cache.put("quy trình duyệt chi phí công tác", {"v": 3})

    assert len(cache) == 2


def test_put_evicts_least_recently_used_entry_not_oldest_inserted():
    """LRU (2026-09-18): entry vua duoc get() HIT phai duoc giu lai uu
    tien hon, du no duoc them vao TRUOC entry khac chua bao gio duoc hoi
    lai - khac FIFO cu (chi nhin thu tu them vao, khong quan tam co dung
    lai hay khong)."""
    cache = _build_cache(max_entries=2)
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"v": "A"})  # them truoc
    cache.put("quy trình duyệt chi phí công tác", {"v": "B"})  # them sau, khong bao gio duoc hoi lai

    assert cache.get("nghỉ phép bao nhiêu ngày một năm") == {"v": "A"}  # A duoc "dung lai" -> thanh MRU

    cache.put("a", {"v": "C"})  # vuot max_entries=2 -> FIFO se loai A (cu nhat), LRU phai loai B

    assert cache.get("nghỉ phép bao nhiêu ngày một năm") == {"v": "A"}  # A van con
    assert cache.get("quy trình duyệt chi phí công tác") is None  # B da bi loai


def test_get_returns_none_after_ttl_expires():
    fake_time = {"t": 1_000.0}
    with patch("app.semantic_cache.time.monotonic", lambda: fake_time["t"]):
        cache = _build_cache(ttl_seconds=10)
        cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})

        fake_time["t"] += 5
        assert cache.get("nghỉ phép bao nhiêu ngày một năm") == {"answer": "12 ngày"}  # chua het TTL

        fake_time["t"] += 6  # tong 11s > ttl_seconds=10
        assert cache.get("nghỉ phép bao nhiêu ngày một năm") is None  # da het han, coi nhu MISS
        assert len(cache) == 0  # entry het han bi don don (prune) khoi cache


def test_ttl_none_disables_expiry():
    fake_time = {"t": 1_000.0}
    with patch("app.semantic_cache.time.monotonic", lambda: fake_time["t"]):
        cache = _build_cache(ttl_seconds=None)
        cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})

        fake_time["t"] += 10_000_000  # rat lau sau, van khong het han vi TTL tat

        assert cache.get("nghỉ phép bao nhiêu ngày một năm") == {"answer": "12 ngày"}


def test_clear_empties_cache():
    cache = _build_cache()
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})
    cache.clear()

    assert len(cache) == 0
    assert cache.get("nghỉ phép bao nhiêu ngày một năm") is None
