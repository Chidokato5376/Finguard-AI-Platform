"""Phiên bản NGHIÊM NGẶT của 14 đặc trưng gốc phụ thuộc thứ tự dòng (FA 2.0 Phase 2, Task 4).

Đặc trưng gốc (src/data/features.py, graph_features.py) tích lũy theo THỨ TỰ DÒNG, nên giao dịch
cùng phút đứng trước trong file được tính là quá khứ. AMLWorld chỉ ghi tới phút và thứ tự trong
phút không mang nghĩa thời gian. Đo trên HI-Small (scripts/fa2_same_minute_order.py): đảo thứ tự
trong phút làm 15% dòng — và 54% dòng rửa tiền — đổi giá trị, và AUPRC của GBDT 18 cột gốc rơi
từ 0,477 xuống 0,228. Nghĩa là một phần lớn tín hiệu đến từ thứ tự ghi file của bộ sinh dữ liệu.

Ở đây mọi đại lượng chỉ dùng giao dịch có thời điểm NHỎ HƠN HẲN t (toàn bộ quá khứ, không cửa
sổ), số tiền quy USD (tỷ giá train) thay vì tiền tệ thanh toán. Kết quả không phụ thuộc thứ tự
dòng và không đổi khi thêm dữ liệu tương lai (tests/test_scenarios.py kiểm cho mọi mô-đun).
"""

from __future__ import annotations

import numpy as np

from src.data.scenarios.stream import LOG_SCALE, MONEY_SCALE, Stream, log1p_f32

NAME = "base_strict"
VERSION = 1
TARGETS = ()
FEATURES = ["bs_log_n_prior", "bs_log_gap", "bs_z_amount", "bs_log_amount_ratio", "bs_new_counterparty",
            "bs_log_n_distinct_cp", "bs_log_n_prior_as_cp", "bs_log_n_distinct_senders",
            "bs_log_amt_out_prior", "bs_log_amt_in_prior", "bs_log_n_in_prior", "bs_passthrough_ratio",
            "bs_flow_imbalance", "bs_log_cp_amt_in_prior"]


def _first_of_pair(s: Stream) -> np.ndarray:
    """1 ở đúng MỘT dòng cho mỗi cặp (gửi, nhận): dòng sớm nhất. Đếm các cờ này trên dòng có thời
    điểm < t ra số đối tác khác nhau trước t — không phụ thuộc dòng nào trong phút đầu được chọn."""
    pair = s.s * s.n_entities + s.r
    order = np.lexsort((np.arange(s.n), s.t, pair))
    flag = np.zeros(s.n, dtype=np.int64)
    flag[order[np.r_[True, pair[order][1:] != pair[order][:-1]]]] = 1
    return flag


def compute(s: Stream) -> dict[str, np.ndarray]:
    first = _first_of_pair(s)
    o_lo, o_hi = s.out.bounds(s.q_s, None)          # khoản chi của người gửi, trước t
    i_lo, i_hi = s.into.bounds(s.q_s, None)         # khoản thu của người gửi, trước t
    r_lo, r_hi = s.into.bounds(s.q_r, None)         # khoản thu của người nhận, trước t

    n_prior = o_hi - o_lo
    _, mean, std = s.window_stats(s.out, o_lo, o_hi)
    log_amt = s.log_usd / LOG_SCALE
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where((n_prior > 1) & (std > 0), (log_amt - mean) / std, 0.0)
    ratio = np.where(n_prior > 0, log_amt - mean, 0.0)

    last_out = s.out.time[np.clip(o_hi - 1, 0, len(s.out.time) - 1)]
    gap = np.where(n_prior > 0, np.log1p(np.maximum(s.t - last_out, 0)), -1.0)

    amt_out = s.out.sum(s.cents, o_lo, o_hi) / MONEY_SCALE
    amt_in = s.into.sum(s.cents, i_lo, i_hi) / MONEY_SCALE
    top, low, total = np.maximum(amt_in, amt_out), np.minimum(amt_in, amt_out), amt_in + amt_out
    with np.errstate(divide="ignore", invalid="ignore"):
        passthrough = np.where(top > 0, low / top, 0.0)
        imbalance = np.where(total > 0, (amt_in - amt_out) / total, 0.0)
    return {
        "bs_log_n_prior": log1p_f32(n_prior),
        "bs_log_gap": gap.astype(np.float32),
        "bs_z_amount": np.clip(z, -5, 5).astype(np.float32),
        "bs_log_amount_ratio": np.clip(ratio, -5, 5).astype(np.float32),
        "bs_new_counterparty": s.first_pair.astype(np.float32),
        "bs_log_n_distinct_cp": log1p_f32(s.out.sum(first, o_lo, o_hi)),
        "bs_log_n_prior_as_cp": log1p_f32(r_hi - r_lo),
        "bs_log_n_distinct_senders": log1p_f32(s.into.sum(first, r_lo, r_hi)),
        "bs_log_amt_out_prior": log1p_f32(amt_out),
        "bs_log_amt_in_prior": log1p_f32(amt_in),
        "bs_log_n_in_prior": log1p_f32(i_hi - i_lo),
        "bs_passthrough_ratio": passthrough.astype(np.float32),
        "bs_flow_imbalance": imbalance.astype(np.float32),
        "bs_log_cp_amt_in_prior": log1p_f32(s.into.sum(s.cents, r_lo, r_hi) / MONEY_SCALE),
    }
