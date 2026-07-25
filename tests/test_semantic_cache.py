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


def test_clear_empties_cache():
    cache = _build_cache()
    cache.put("nghỉ phép bao nhiêu ngày một năm", {"answer": "12 ngày"})
    cache.clear()

    assert len(cache) == 0
    assert cache.get("nghỉ phép bao nhiêu ngày một năm") is None
