"""Đồ thị giao dịch có hướng theo thời gian, lưu dạng mảng (CSR) để truy vấn nhanh trên hàng triệu cạnh.

Node = tài khoản; cạnh = một giao dịch, giữ nguyên thời điểm, USD, kênh, điểm mô hình (nếu có) và
khóa ổn định (gửi|nhận|thời điểm|số tiền gốc) để mã mạng con không đổi giữa các lần chạy.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "fa2_network.yaml"


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path or os.environ.get("FINGUARD_FA2_NETWORK") or DEFAULT_CONFIG)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class TemporalGraph:
    edges: pd.DataFrame            # eid, src, dst, t (giây), usd, channel, score, key, row
    nodes: np.ndarray              # tên tài khoản theo mã node
    in_order: np.ndarray = field(init=False)
    in_ptr: np.ndarray = field(init=False)
    out_order: np.ndarray = field(init=False)
    out_ptr: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = len(self.nodes)
        dst, src, t = self.edges["dst"].to_numpy(), self.edges["src"].to_numpy(), self.edges["t"].to_numpy()
        self.in_order = np.lexsort((t, dst))
        self.in_ptr = np.searchsorted(dst[self.in_order], np.arange(n + 1))
        self.out_order = np.lexsort((t, src))
        self.out_ptr = np.searchsorted(src[self.out_order], np.arange(n + 1))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, usd: np.ndarray, score: np.ndarray | None = None,
                   drop_self_loops: bool = True) -> "TemporalGraph":
        """frame cần account_id, counterparty_id, timestamp, amount, channel. Giữ chỉ số dòng gốc ở `row`."""
        src_name = frame["account_id"].astype(str).to_numpy()
        dst_name = frame["counterparty_id"].astype(str).to_numpy()
        keep = ~(src_name == dst_name) if drop_self_loops else np.ones(len(frame), bool)
        codes, nodes = pd.factorize(np.concatenate([src_name[keep], dst_name[keep]]))
        m = int(keep.sum())
        ts = pd.to_datetime(frame["timestamp"]).to_numpy()[keep]
        amount = frame["amount"].to_numpy(np.float64)[keep]
        edges = pd.DataFrame({
            "eid": np.arange(m), "row": np.flatnonzero(keep), "src": codes[:m], "dst": codes[m:],
            "t": ts.astype("datetime64[s]").astype(np.int64), "usd": np.asarray(usd, np.float64)[keep],
            "channel": frame["channel"].astype(str).to_numpy()[keep],
            "score": (np.asarray(score, np.float64)[keep] if score is not None else np.full(m, np.nan)),
        })
        edges["key"] = (pd.Series(src_name[keep]) + "|" + pd.Series(dst_name[keep]) + "|"
                        + pd.Series(ts.astype("datetime64[m]").astype(str)) + "|" + pd.Series(amount).map("{:.2f}".format)).to_numpy()
        return cls(edges=edges, nodes=np.asarray(nodes, dtype=object))

    @property
    def degree(self) -> np.ndarray:
        return np.diff(self.in_ptr) + np.diff(self.out_ptr)

    def in_edges(self, node: int) -> np.ndarray:
        return self.in_order[self.in_ptr[node]:self.in_ptr[node + 1]]

    def out_edges(self, node: int) -> np.ndarray:
        return self.out_order[self.out_ptr[node]:self.out_ptr[node + 1]]

    def name(self, node: int) -> str:
        return str(self.nodes[node])
