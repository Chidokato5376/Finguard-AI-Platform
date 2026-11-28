"""RFD-B · Chuyển tiếp: người GỬI như một tài khoản trung gian — tiền vào trước, chuyển đi sau.

Hỏi cho giao dịch s → r tại t, trong [t − W, t): s đã nhận từ bao nhiêu nguồn, bao nhiêu USD;
khoản nhận đầu / cuối cách t bao lâu (thời gian giữ tiền); tổng ra (kể cả giao dịch này) so
với tổng vào; đã có bao nhiêu khoản ra kể từ khoản nhận cuối; số tiền giao dịch này giống
mức nhận điển hình tới đâu.

GIỚI HẠN: AMLWorld không có số dư nên KHÔNG ghép nối được "đồng tiền vào chính là đồng tiền
ra". `rrt_s_out_in_ratio_w` là chỉ báo TỔNG HỢP vào/ra trong cửa sổ, không phải truy vết.
"""

from __future__ import annotations

import numpy as np

from src.data.scenarios.rfd_config import CONFIG
from src.data.scenarios.rfd_fan_in import ratio
from src.data.scenarios.stream import LOG_SCALE, MONEY_SCALE, Stream, log1p_f32

NAME = "rfd_rapid_transfer"
WINDOW = CONFIG.window(NAME.removeprefix("rfd_"))
VERSION = f"1|W={WINDOW}"
TARGETS = ("GATHER-SCATTER", "STACK", "SCATTER-GATHER", "RANDOM")
FEATURES = ["rrt_s_log_n_src_w", "rrt_s_log_in_usd_w", "rrt_s_log_hold_first_min_w",
            "rrt_s_log_hold_last_min_w", "rrt_s_out_in_ratio_w", "rrt_s_log_n_out_since_last_in",
            "rrt_s_amt_sim_mean_in_w"]


def compute(s: Stream) -> dict[str, np.ndarray]:
    in_lo, in_hi = s.into.bounds(s.q_s, WINDOW)
    has_in = in_hi > in_lo
    n_src = s.in_distinct.count(s.q_s, WINDOW)
    usd_in = s.into.sum(s.cents, in_lo, in_hi) / MONEY_SCALE
    out_lo, out_hi = s.out.bounds(s.q_s, WINDOW)
    usd_out = s.out.sum(s.cents, out_lo, out_hi) / MONEY_SCALE + s.cents / MONEY_SCALE

    last = len(s.into.time) - 1
    first_t = s.into.time[np.minimum(in_lo, last)]
    last_t = s.into.time[np.clip(in_hi - 1, 0, last)]
    hold_first = np.where(has_in, np.log1p(np.maximum(s.t - first_t, 0) / 60.0), -1.0)
    hold_last = np.where(has_in, np.log1p(np.maximum(s.t - last_t, 0) / 60.0), -1.0)

    # Khoản ra của s có thời điểm > khoản nhận cuối và < t (khóa = thực thể·base + thời điểm).
    since = np.searchsorted(s.out.keys, s.s * s.base + last_t, side="right")
    n_after = np.maximum(out_hi - since, 0)

    _, mean_in, _ = s.window_stats(s.into, in_lo, in_hi)
    distance = np.abs(s.log_usd / LOG_SCALE - mean_in)
    return {
        "rrt_s_log_n_src_w": log1p_f32(n_src),
        "rrt_s_log_in_usd_w": log1p_f32(usd_in),
        "rrt_s_log_hold_first_min_w": hold_first.astype(np.float32),
        "rrt_s_log_hold_last_min_w": hold_last.astype(np.float32),
        "rrt_s_out_in_ratio_w": np.clip(ratio(usd_out, usd_in), -1.0, 10.0).astype(np.float32),
        "rrt_s_log_n_out_since_last_in": np.where(has_in, np.log1p(n_after), -1.0).astype(np.float32),
        "rrt_s_amt_sim_mean_in_w": np.where(has_in, np.exp(-distance), 0.0).astype(np.float32),
    }
