"""
Semantic cache: cache cau tra loi theo CAU HOI TUONG DUONG NGU NGHIA
(cosine similarity giua embedding cau hoi moi va cau hoi da hoi truoc do >
threshold) - khac exact-match cache (key = chuoi y het) se bo lo cap cau
hoi dien dat khac nhau nhung cung y (vd "nghỉ phép bao nhiêu ngày" vs "cho
tôi biết số ngày nghỉ phép mỗi năm").

Dung LAI _cosine_similarity tu app/conflict_detection.py (cung ham da
dung o Case 8 tang 2 va Case 11) - khong dinh nghia lai cosine similarity
o noi thu 3 trong project.

Threshold mac dinh THAP HON nguong 0.97 cua Case 8/11 (noi dung TRUNG LAP
tuyet doi can rat chat de khong xoa nham du lieu that khac nhau) vi day la
bai toan khac: "hoi TUONG DUONG" chap nhan bien do dien dat rong hon 1
chut ma van an toan tra loi cache (sai 1 lan cache-hit chi lam tra loi
cham hon binh thuong 1 chut do sai, khong lam MAT du lieu nhu dedup sai).

Cache luu trong RAM (list), KHONG persist qua restart process - dung cho 1
phien serving (vd giua nhieu request FastAPI trong cung 1 lan chay
server). Can persist qua restart / chia se giua nhieu worker process thi
phai chuyen sang backend ngoai (Redis...) - chua can o quy mo hien tai.
"""
from __future__ import annotations

import time

from app.conflict_detection import _cosine_similarity

DEFAULT_THRESHOLD = 0.95
DEFAULT_MAX_ENTRIES = 500
# Luoi an toan thu 2 (2026-09-18): tu dong het han sau N giay ke ca khong ai
# chu dong xoa - phong truong hop co duong cap nhat du lieu nao do quen goi
# clear_semantic_cache(). 4 tieng ~ 1 ca lam viec, du ngan de khong tra loi
# qua cu, du dai de van huong loi cache trong ngay.
DEFAULT_TTL_SECONDS: float | None = 4 * 60 * 60


class SemanticCache:
    def __init__(
        self,
        embeddings,
        threshold: float = DEFAULT_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ttl_seconds: float | None = DEFAULT_TTL_SECONDS,
    ):
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        # (vector, question, payload, cached_at) - cached_at dung
        # time.monotonic() (khong bi anh huong boi chinh gio he thong),
        # CO Y giu nguyen khi entry duoc dua ve cuoi list luc LRU-hit (TTL
        # tinh theo luc DUA VAO cache, khong "lam moi" theo luc duoc hoi
        # lai - muc dich la phat hien du lieu goc co the da doi, khong phai
        # do do "hot" cua cau hoi).
        self._entries: list[tuple[list[float], str, dict, float]] = []

    def _prune_expired(self) -> None:
        if self.ttl_seconds is None or not self._entries:
            return
        cutoff = time.monotonic() - self.ttl_seconds
        self._entries = [e for e in self._entries if e[3] >= cutoff]

    def get(self, question: str) -> dict | None:
        """Tra ve payload da cache neu co cau hoi cu ĐỦ giong ve ngu nghia
        (similarity > threshold) VA chua het TTL, nguoc lai None (cache
        miss). Neu co NHIEU entry vuot threshold, chon entry co similarity
        CAO NHAT. Cache HIT dua entry do ve CUOI danh sach (LRU: danh dau
        vua duoc dung, song eviction trong put())."""
        self._prune_expired()
        if not self._entries:
            return None
        vec = self.embeddings.embed_query(question)
        best_score = -1.0
        best_idx = None
        for i, (cached_vec, _cached_question, _payload, _cached_at) in enumerate(self._entries):
            score = _cosine_similarity(vec, cached_vec)
            if score > best_score:
                best_score = score
                best_idx = i
        if best_score > self.threshold:
            entry = self._entries.pop(best_idx)
            self._entries.append(entry)
            return entry[2]
        return None

    def put(self, question: str, payload: dict) -> None:
        """Luu cau tra loi moi vao cache. Loai bo entry LRU (Least Recently
        Used - lau nhat CHUA duoc hoi lai, khac FIFO cu chi nhin thoi gian
        THEM VAO) khi vuot max_entries - entry hay duoc hoi lai da duoc dua
        ve cuoi list o get(), nen entry o dau list luon la entry it dung
        nhat."""
        self._prune_expired()
        vec = self.embeddings.embed_query(question)
        self._entries.append((vec, question, payload, time.monotonic()))
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
