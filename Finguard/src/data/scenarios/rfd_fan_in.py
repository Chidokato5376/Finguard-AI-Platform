"""RFD-A · Gom tiền (FAN-IN) vào người NHẬN của giao dịch, trong cửa sổ cấu hình được.

Hỏi cho giao dịch s → r tại t: trước t (trong [t − W, t)), tài khoản r đã nhận tiền từ bao
nhiêu nguồn, bao nhiêu lần, bao nhiêu USD, nguồn có đa dạng không, và dòng vào có dồn vào
khoảng gần đây không. Khác `fan_in` (24 giờ cố định): W mặc định 7 ngày, có độ đa dạng nguồn
và độ tập trung theo thời gian.

Chưa triển khai: chỉ số tập trung Herfindahl theo nguồn (cần tổng bình phương theo từng cặp
trong cửa sổ trượt — chi phí O(Σ kích thước cửa sổ), không an toàn với tài khoản lớn ở
HI-Medium). Độ đa dạng nguồn = số nguồn / số lần nhận là chỉ báo thay thế rẻ hơn.
"""

from __future__ import annotations

import numpy as np

from src.data.scenarios.rfd_config import CONFIG
from src.data.scenarios.stream import MONEY_SCALE, Stream, log1p_f32

NAME = "rfd_fan_in"
WINDOW = CONFIG.window(NAME.removeprefix("rfd_"))
RECENT = min(CONFIG.recent, WINDOW)
VERSION = f"1|W={WINDOW}|R={RECENT}"
TARGETS = ("FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER")
FEATURES = ["rfi_r_log_n_src_w", "rfi_r_log_n_in_w", "rfi_r_log_in_usd_w", "rfi_r_src_diversity_w",
            "rfi_r_recent_share"]


def ratio(num: np.ndarray, den: np.ndarray, empty: float = -1.0) -> np.ndarray:
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, empty).astype(np.float32)


def compute(s: Stream) -> dict[str, np.ndarray]:
    lo, hi = s.into.bounds(s.q_r, WINDOW)
    n_in = hi - lo
    n_src = s.in_distinct.count(s.q_r, WINDOW)
    usd = s.into.sum(s.cents, lo, hi) / MONEY_SCALE
    r_lo, r_hi = s.into.bounds(s.q_r, RECENT)
    recent = s.into.sum(s.cents, r_lo, r_hi) / MONEY_SCALE
    return {
        "rfi_r_log_n_src_w": log1p_f32(n_src),
        "rfi_r_log_n_in_w": log1p_f32(n_in),
        "rfi_r_log_in_usd_w": log1p_f32(usd),
        "rfi_r_src_diversity_w": ratio(n_src, n_in),
        "rfi_r_recent_share": ratio(recent, usd),
    }
