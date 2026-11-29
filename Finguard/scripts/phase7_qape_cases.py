"""FA 2.0 Phase 7 — benchmark QAPE phân bổ hồ sơ (Task 5).

So sánh FIFO / ưu tiên / greedy / ILP / QUBO-SA / QAOA trên các lô hồ sơ MÔ PHỎNG (synthetic_batch: phân bố nguồn, ưu tiên,
hạn là giả định — không phải số liệu ngân hàng). Ghi reports/phase_07_str_qape/resource_optimization_benchmark.csv
và bảng tóm tắt.

    python -X utf8 scripts/phase7_qape_cases.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.qape.case_allocation import load_config, run_all, synthetic_batch  # noqa: E402

OUT = ROOT / "reports" / "phase_07_str_qape"
GRID = [(6, 2), (20, 3), (50, 5), (100, 8), (200, 12)]   # (số hồ sơ, số cán bộ)
TIGHT = [1.2, 1.6]                                         # tổng giờ ước tính / tổng quỹ giờ
SEEDS = [1, 2, 3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="chỉ lô ≤ 50 hồ sơ, 1 seed")
    args = ap.parse_args()
    cfg = load_config()
    grid = [g for g in GRID if g[0] <= 50] if args.quick else GRID
    seeds = SEEDS[:1] if args.quick else SEEDS
    rows = []
    for n, k in grid:
        for tight in TIGHT:
            for seed in seeds:
                tasks, invs = synthetic_batch(n, k, tight, cfg, seed=seed)
                which = ["fifo", "priority", "greedy", "ilp", "qubo_sa"] + (["qaoa"] if n <= cfg["solvers"]["qaoa_max_cases"] else [])
                for a in run_all(tasks, invs, cfg, which=which, seed=seed):
                    rows.append({"n_cases": n, "n_investigators": k, "tightness": tight, "seed": seed, "solver": a.solver,
                                 "status": a.status, **a.metrics, "note": a.note, "data": "MÔ PHỎNG"})
                    m = a.metrics
                    print(f"n={n:3d} k={k:2d} tight={tight} seed={seed} {a.solver:22s} {a.status:10s} "
                          f"xử lý={m['cases_processed']:3d} RRcao={m['high_risk_prioritized']}/{m['high_risk_total']} "
                          f"bắt buộc={m['mandatory_assigned']}/{m['mandatory_total']} ok={m['constraints_satisfied']} "
                          f"LP={m['quality_vs_lp_bound']} t={m['runtime_s']}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "resource_optimization_benchmark.csv", index=False, encoding="utf-8-sig")
    ok = df[df["status"] != "skipped"]
    summ = ok.groupby(["n_cases", "solver"], sort=False).agg(
        runs=("seed", "size"), processed=("cases_processed", "mean"), high_risk_share=("high_risk_prioritized", "sum"),
        high_risk_total=("high_risk_total", "sum"), mandatory_ok=("mandatory_violations", lambda s: int((s == 0).sum())),
        constraints_ok=("constraints_satisfied", "sum"), workload=("workload_hours", "mean"),
        quality_lp=("quality_vs_lp_bound", "mean"), quality_ilp=("quality_vs_ilp", "mean"), runtime=("runtime_s", "mean"),
        optimal=("status", lambda s: int((s == "optimal").sum()))).reset_index()
    summ["high_risk_share"] = (summ["high_risk_share"] / summ["high_risk_total"]).round(4)
    summ = summ.drop(columns="high_risk_total").round(4)
    summ.to_csv(OUT / "resource_optimization_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
