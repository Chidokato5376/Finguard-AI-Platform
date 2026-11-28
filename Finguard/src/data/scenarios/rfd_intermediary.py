"""RFD-D · Mạng trung gian nhiều tầng, quan sát được từ chuỗi giao dịch trong quá khứ.

Với mỗi dòng j (s_j → r_j tại t_j), gọi d₁(j) = 1 nếu s_j đã NHẬN tiền trong [t_j − W, t_j).
Tầng k: d_k(j) = 1 nếu s_j đã nhận, trong cửa sổ, ít nhất một khoản từ một dòng có d_{k−1} = 1.
Độ sâu chuỗi = d₁ + … + d_cap: số tầng chuyển tiếp liên tiếp phía trước người gửi (mỗi bước
nằm trong một cửa sổ W; cả chuỗi có thể dài hơn W). Mọi d_k chỉ dùng dòng có thời điểm nhỏ hơn
hẳn t_j nên thêm dữ liệu tương lai không đổi được giá trị cũ.

Đây là ĐƯỜNG ĐI GIAO DỊCH quan sát được, không phải truy vết dòng tiền (không có số dư).
Số tài khoản trong mạng, số đường đi, kích thước mạng: thuộc Network Engine (Phase 4), tính
trên mạng con, không phải đặc trưng từng dòng.
"""

from __future__ import annotations

import numpy as np

from src.data.scenarios.rfd_config import CONFIG
from src.data.scenarios.stream import Stream, log1p_f32

NAME = "rfd_intermediary"
WINDOW = CONFIG.window(NAME.removeprefix("rfd_"))
CAP = CONFIG.chain_depth_cap
VERSION = f"1|W={WINDOW}|cap={CAP}"
TARGETS = ("STACK", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM")
FEATURES = ["rim_r_is_forwarder_w", "rim_s_log_n_in_from_intermediary_w", "rim_s_chain_depth_w"]


def compute(s: Stream) -> dict[str, np.ndarray]:
    lo, hi = s.into.bounds(s.q_s, WINDOW)
    level = (hi > lo).astype(np.int64)          # d₁ cho từng dòng (theo người gửi của dòng đó)
    from_intermediary = s.into.sum(level, lo, hi)  # khoản vào của s mà người gửi là trung gian
    depth = level.copy()
    for _ in range(CAP - 1):
        level = (s.into.sum(level, lo, hi) > 0).astype(np.int64)
        if not level.any():
            break
        depth += level

    # Người nhận vừa nhận vừa chuyển đi trong cửa sổ → đích là một tài khoản trung gian đang hoạt động.
    r_in_lo, r_in_hi = s.into.bounds(s.q_r, WINDOW)
    r_out_lo, r_out_hi = s.out.bounds(s.q_r, WINDOW)
    forwarder = (r_in_hi > r_in_lo) & (r_out_hi > r_out_lo)
    return {
        "rim_r_is_forwarder_w": forwarder.astype(np.float32),
        "rim_s_log_n_in_from_intermediary_w": log1p_f32(from_intermediary),
        "rim_s_chain_depth_w": depth.astype(np.float32),
    }
