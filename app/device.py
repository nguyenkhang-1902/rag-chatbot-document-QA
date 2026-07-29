"""Chon device (cuda/cpu) dung chung cho embedding (app/vectorstore.py) va
reranker (app/reranker.py) - tach rieng module nay (thay vi goi torch.cuda.
is_available() rai rac o 2 noi) de mock 1 diem duy nhat trong test, khong
phai import torch that (nang, chi can khi thuc su chay model).

Xem docs/engineering/plans/2026-07-27-hardware-upgrade-benchmark-design.md
Phase 1 - GPU-accelerate embedding/reranker, giu fallback CPU neu CUDA
khong san co (driver thieu, khong co GPU NVIDIA, torch ban CPU-only)."""
from __future__ import annotations


def resolve_device() -> str:
    """Tra ve 'cuda' neu torch phat hien GPU kha dung, nguoc lai 'cpu'."""
    import torch  # import cuc bo - torch nang, chi tai khi thuc su can chon device

    return "cuda" if torch.cuda.is_available() else "cpu"
