"""RFD-C · Phân tán tiền (FAN-OUT) từ người GỬI của giao dịch, trong cửa sổ cấu hình được.

Hỏi cho giao dịch s → r tại t: trước t, s đã chuyển cho bao nhiêu đích, bao nhiêu lần, bao
nhiêu USD, đích có đa dạng không, các khoản có đều nhau không (dấu hiệu chia nhỏ), và dòng ra
có dồn vào khoảng gần đây không. Đa dạng ngân hàng đích đã có ở `cb_log_n_banks_7d`.
"""

from __future__ import annotations

import numpy as np

from src.data.scenarios.rfd_config import CONFIG
from src.data.scenarios.rfd_fan_in import ratio
from src.data.scenarios.stream import MONEY_SCALE, Stream, log1p_f32

NAME = "rfd_fan_out"
WINDOW = CONFIG.window(NAME.removeprefix("rfd_"))
RECENT = min(CONFIG.recent, WINDOW)
VERSION = f"1|W={WINDOW}|R={RECENT}"
TARGETS = ("FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER")
FEATURES = ["rfo_s_log_n_dst_w", "rfo_s_log_n_out_w", "rfo_s_log_out_usd_w", "rfo_s_dst_diversity_w",
            "rfo_s_log_amt_std_w", "rfo_s_recent_share"]


def compute(s: Stream) -> dict[str, np.ndarray]:
    lo, hi = s.out.bounds(s.q_s, WINDOW)
    n_out, _, std = s.window_stats(s.out, lo, hi)
    n_dst = s.out_distinct.count(s.q_s, WINDOW)
    usd = s.out.sum(s.cents, lo, hi) / MONEY_SCALE
    r_lo, r_hi = s.out.bounds(s.q_s, RECENT)
    recent = s.out.sum(s.cents, r_lo, r_hi) / MONEY_SCALE
    return {
        "rfo_s_log_n_dst_w": log1p_f32(n_dst),
        "rfo_s_log_n_out_w": log1p_f32(n_out),
        "rfo_s_log_out_usd_w": log1p_f32(usd),
        "rfo_s_dst_diversity_w": ratio(n_dst, n_out),
        # −1: chưa đủ 2 khoản để nói về độ đều; 0 = các khoản (theo log USD) giống hệt nhau.
        "rfo_s_log_amt_std_w": np.where(n_out > 1, std, -1.0).astype(np.float32),
        "rfo_s_recent_share": ratio(recent, usd),
    }
