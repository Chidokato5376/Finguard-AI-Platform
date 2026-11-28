"""Chỉ báo rủi ro mạng lưới — tổng hợp có kiểm soát, giải thích được, kiểm định được.

Không cộng điểm giao dịch, điểm tài khoản và điểm cấu trúc với nhau. Mỗi mạng con có HAI trục
tách bạch:

  1. Bằng chứng mô hình (NRI_model) = 1 − Π_{e ∈ top-k} (1 − p_e)
     p_e = xác suất ước tính của giao dịch e, hiệu chỉnh isotonic trên val-chọn. Đây là "noisy-OR":
     xác suất có ít nhất một giao dịch rửa tiền NẾU các giao dịch độc lập. Giả định độc lập
     không đúng trong một mạng lưới, nên kết quả chỉ là CHỈ BÁO xếp hạng — KHÔNG phải xác suất
     rửa tiền đã hiệu chuẩn ở cấp mạng lưới (chưa có ground truth cấp mạng để hiệu chuẩn).
  2. Bằng chứng cấu trúc = loại mẫu + các số đo của mẫu (số nguồn/đích, thời gian giữ tiền, số
     tầng…). Hiển thị nguyên trạng, dùng để LỌC và GIẢI THÍCH, không quy đổi thành điểm.

Kiểm định: AUPRC của NRI_model ở cấp mạng con, so với nhãn "mạng con chứa ≥ 1 giao dịch rửa tiền",
đối chiếu với xếp hạng chỉ theo cấu trúc (scripts/phase4_network.py).
"""

from __future__ import annotations

import numpy as np


def fit_calibrator(scores: np.ndarray, labels: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, labels.astype(float))


def noisy_or(probabilities: np.ndarray, k: int = 5) -> float:
    p = np.sort(np.clip(np.asarray(probabilities, np.float64), 0.0, 1.0))[::-1][:k]
    return float(1.0 - np.prod(1.0 - p)) if len(p) else 0.0


STRUCTURAL_SIZE = {"FAN_IN": "n_partners", "FAN_OUT": "n_partners", "RELAY": "n_links",
                   "GATHER_SCATTER": "n_sources", "CHAIN": "layers"}


def structural_size(subgraph: dict) -> float:
    """Số đo cấu trúc chính của từng loại mẫu — chỉ dùng làm mốc so sánh xếp hạng, không cộng vào NRI."""
    return float(subgraph["metrics"].get(STRUCTURAL_SIZE[subgraph["type"]], 0))
