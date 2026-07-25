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

from app.conflict_detection import _cosine_similarity

DEFAULT_THRESHOLD = 0.95
DEFAULT_MAX_ENTRIES = 500


class SemanticCache:
    def __init__(
        self,
        embeddings,
        threshold: float = DEFAULT_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ):
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_entries = max_entries
        self._entries: list[tuple[list[float], str, dict]] = []  # (vector, question, payload)

    def get(self, question: str) -> dict | None:
        """Tra ve payload da cache neu co cau hoi cu ĐỦ giong ve ngu nghia
        (similarity > threshold), nguoc lai None (cache miss). Neu co
        NHIEU entry vuot threshold, chon entry co similarity CAO NHAT."""
        if not self._entries:
            return None
        vec = self.embeddings.embed_query(question)
        best_score = -1.0
        best_payload = None
        for cached_vec, _cached_question, payload in self._entries:
            score = _cosine_similarity(vec, cached_vec)
            if score > best_score:
                best_score = score
                best_payload = payload
        if best_score > self.threshold:
            return best_payload
        return None

    def put(self, question: str, payload: dict) -> None:
        """Luu cau tra loi moi vao cache. Loai bo entry CU NHAT (FIFO don
        gian) khi vuot max_entries - chua can chien luoc eviction thong
        minh hon (LRU/LFU) o quy mo serving hien tai cua project."""
        vec = self.embeddings.embed_query(question)
        self._entries.append((vec, question, payload))
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
