"""FA 2.0 Phase 8, Task 3 — độ bền của Rapid Fund Dispersion Engine (Phase 4) trên dữ liệu MÔ PHỎNG.

Bơm một mẫu (src/simulation/patterns.py) vào giao dịch nền, thay đổi từng tham số, chạy engine với cấu hình
config/fa2_network.yaml (neo cảnh báo bật). Giả lập mô hình cảnh báo ĐÚNG MỘT giao dịch của mẫu (điểm 1,0); giao dịch
nền có điểm < ngưỡng. Như vậy phép thử đo khả năng engine DỰNG LẠI cấu trúc từ một cảnh báo, tách khỏi chất lượng
mô hình (đo riêng trên tập test có nhãn thật).

Thành công = có mạng con đúng loại chứa ≥ 50% giao dịch của phần mẫu tương ứng.

    python -X utf8 scripts/phase8_robustness.py [--reps 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.network import detect  # noqa: E402
from src.network.graph import TemporalGraph, load_config  # noqa: E402
from src.simulation import patterns as SP  # noqa: E402

OUT = ROOT / "reports" / "phase_08_validation"
GRIDS = {
    "n_sources": [2, 3, 4, 5, 6, 8, 12, 20],
    "n_destinations": [2, 3, 4, 5, 6, 8, 12, 20],
    "hold_hours": [0.5, 6, 24, 48, 72, 96, 168],
    "n_layers": [1, 2, 3, 4, 5, 6],
    "dispersion_hours": [1, 6, 24, 48, 72, 120, 168],
}
TARGET = {"n_sources": ("A:fan_in", "FAN_IN"), "n_destinations": ("A:fan_out", "FAN_OUT"),
          "hold_hours": ("A:", "GATHER_SCATTER"), "n_layers": ("B:chain", "CHAIN"),
          "dispersion_hours": ("A:fan_out", "FAN_OUT")}


def one(param: str, value, rep: int, cfg: dict) -> dict:
    bg = SP.background(n_accounts=400, days=10, tx_per_day=600, seed=100 + rep)
    if param == "n_layers":
        pat = SP.layered_chain(n_layers=int(value), width=2, hold_hours=2.0, seed=rep)
    else:
        kw = {"n_sources": 8, "n_destinations": 8, "hold_hours": 6.0, "dispersion_hours": 12.0}
        kw[param] = value
        pat = SP.fan_in_fan_out(seed=rep, **kw)
    df = SP.combine(bg, pat)
    rng = np.random.default_rng(rep)
    score = rng.uniform(0, 0.5, len(df))
    inj = (df["sim_pattern"] != "").to_numpy()
    prefix, kind = TARGET[param]
    in_part = df["sim_pattern"].str.startswith(prefix).to_numpy()
    score[int(np.flatnonzero(in_part)[0])] = 1.0  # mô hình cảnh báo đúng MỘT giao dịch (đầu tiên) của phần mẫu đang đo
    g = TemporalGraph.from_frame(df, usd=df["amount_usd"].to_numpy(), score=score)
    c = {**cfg, "chain": {**cfg["chain"], "seed_min_score": 0.9}}
    subs = detect.run(g, c)
    part = set(np.flatnonzero(in_part))
    sink = df.loc[in_part, "counterparty_id"].iloc[-1] if param == "n_layers" else None
    row_of = g.edges["row"].to_numpy()
    best, typed, reach = 0.0, False, False
    for s in subs:
        if s["type"] != kind:
            continue
        rows = set(row_of[s["eids"]])
        if rows & part:
            typed = True
            reach = reach or (sink is not None and sink in s["roles"])
        best = max(best, len(rows & part) / max(len(part), 1))
    found_any = any(set(row_of[s["eids"]]) & set(np.flatnonzero(inj)) for s in subs)
    return {"param": param, "value": value, "rep": rep, "target": kind, "coverage": best, "detected": best >= 0.5,
            "typed_subgraph_on_pattern": typed, "chain_reaches_sink": reach if param == "n_layers" else None,
            "any_subgraph_on_pattern": bool(found_any), "n_subgraphs": len(subs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    rows = [one(p, v, r, cfg) for p, vals in GRIDS.items() for v in vals for r in range(args.reps)]
    df = pd.DataFrame(rows)
    df["data"] = "MÔ PHỎNG"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "robustness_simulated_runs.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby(["param", "value", "target"], sort=False).agg(
        detection_rate=("detected", "mean"), mean_coverage=("coverage", "mean"),
        typed_rate=("typed_subgraph_on_pattern", "mean"), any_subgraph_rate=("any_subgraph_on_pattern", "mean"),
        sink_rate=("chain_reaches_sink", lambda x: x.dropna().astype(float).mean() if x.notna().any() else np.nan),
        reps=("rep", "size")).reset_index()
    summ.round(3).to_csv(OUT / "robustness_simulated_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
