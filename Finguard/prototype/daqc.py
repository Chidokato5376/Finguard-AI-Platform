"""Đọc kết quả nghiên cứu DAQC (chỉ đọc) và một ví dụ nhỏ giải thích bài toán chọn tổ hợp. Không chạy lượng tử trên web."""

from __future__ import annotations

import itertools
import json

import numpy as np

import core

PATH = core.BUNDLE / "daqc" / "results.json"


def available() -> bool:
    return PATH.exists()


def results() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10 tài khoản GIẢ ĐỊNH: điểm AI, mức trùng lặp từng cặp, vị trí vẽ. Ba cụm, cụm đầu điểm cao nhưng trùng nhau."""
    score = np.array([.95, .92, .90, .88, .80, .76, .72, .70, .64, .60])
    group = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    overlap = np.where(group[:, None] == group[None, :], .55, .05)
    np.fill_diagonal(overlap, 0)
    centre = np.array([[0, 0], [2.6, .9], [2.4, -1.3]])
    pos = np.zeros((10, 2))
    for g in range(3):
        ids = np.where(group == g)[0]
        ang = np.linspace(0, 2 * np.pi, len(ids), endpoint=False) + .5
        pos[ids] = centre[g] + .62 * np.c_[np.cos(ang), np.sin(ang)]
    return score, overlap, pos


def value(pick, score, overlap, weight: float) -> float:
    return float(sum(score[i] for i in pick) - weight * sum(overlap[i, j] for i, j in itertools.combinations(pick, 2)))


def best_group(score, overlap, k: int, weight: float) -> tuple[int, ...]:
    """Nghiệm tối ưu bằng vét cạn mọi tổ hợp k tài khoản."""
    return max(itertools.combinations(range(len(score)), k), key=lambda c: value(c, score, overlap, weight))
