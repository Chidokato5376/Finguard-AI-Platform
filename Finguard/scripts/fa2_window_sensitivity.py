"""FA 2.0 Phase 2 — độ nhạy của đặc trưng RFD theo độ dài cửa sổ (tính trong bộ nhớ, KHÔNG ghi kho).

Với mỗi W ∈ {24, 72, 168} giờ: tính lại 4 mô-đun rfd_* trên toàn tuyến thời gian, đo trên NỬA ĐẦU
val (val-chọn): AUPRC đơn biến (lấy hướng tốt hơn), tương quan Spearman lớn nhất với bộ 28 cột,
và tỷ lệ "bão hòa" (giá trị bằng nhau ở trung vị lớp dương và lớp âm).

    python -X utf8 scripts/fa2_window_sensitivity.py --dataset HI-Small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from pandas.api.types import union_categoricals  # noqa: E402

from src.data.scenarios import REGISTRY, RFD_MODULES  # noqa: E402
from src.data.scenarios.fx import to_usd  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402
from src.data.scenarios.stream import HOUR, Stream  # noqa: E402

DATASETS = {"HI-Small": "processed_aml_v2", "HI-Medium": "processed_hi_medium"}
COLUMNS = ["account_id", "counterparty_id", "timestamp", "amount", "channel", "currency"]
OUT = ROOT / "reports" / "phase_02_feature_engineering"


def build_stream(processed: Path) -> tuple[Stream, dict[str, int]]:
    frames = {s: pd.read_parquet(processed / f"amlworld_{s}.parquet", columns=COLUMNS)
              for s in ("train", "val", "test", "drift") if (processed / f"amlworld_{s}.parquet").exists()}
    sizes = {s: len(f) for s, f in frames.items()}
    rates = json.loads((processed / "scenarios" / "fx_rates.json").read_text(encoding="utf-8"))["rates"]
    ordered = list(frames.values())
    ids = union_categoricals([f["account_id"].astype("category").array for f in ordered]
                             + [f["counterparty_id"].astype("category").array for f in ordered])
    total = sum(sizes.values())
    codes = np.asarray(ids.codes, dtype=np.int64)
    channels = union_categoricals([f["channel"].astype("category").array for f in ordered])
    seconds = np.concatenate([pd.to_datetime(f["timestamp"]).dt.as_unit("s").astype("int64").to_numpy()
                              for f in ordered])
    usd = np.concatenate([to_usd(f["amount"].to_numpy(), f["currency"], rates) for f in ordered])
    stream = Stream(codes[:total], codes[total:], seconds, usd, np.asarray(channels.codes, np.int64),
                    list(channels.categories), np.asarray(ids.categories, dtype=object))
    return stream, sizes


def main() -> int:
    from sklearn.metrics import average_precision_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HI-Small", choices=sorted(DATASETS))
    parser.add_argument("--hours", default="24,72,168")
    args = parser.parse_args()
    t0 = time.monotonic()
    processed = ROOT / "data" / DATASETS[args.dataset]
    stream, sizes = build_stream(processed)
    from scripts.phase3_benchmark import BASE28 as base28  # gói web nay có 42 cột, ở đây chỉ dùng 28 cột gốc
    val = read_split(processed / "amlworld_val.parquet", base28 + ["label", "eval_universe", "timestamp"])
    offset = sizes["train"]
    universe = val["eval_universe"].fillna(True).astype(bool).to_numpy()
    order = np.argsort(val["timestamp"].to_numpy(), kind="stable")
    keep = np.zeros(len(val), bool)
    keep[order[: len(val) // 2]] = True
    keep &= universe
    y = val["label"].astype(bool).to_numpy()[keep]
    ranks28 = val.loc[keep, base28].rank().to_numpy()

    rows = []
    for hours in [float(h) for h in args.hours.split(",")]:
        for name in RFD_MODULES:
            module = REGISTRY[name]
            saved = module.WINDOW, getattr(module, "RECENT", None)
            module.WINDOW = int(hours * HOUR)
            if saved[1] is not None:
                module.RECENT = min(saved[1], module.WINDOW)
            values = module.compute(stream)
            module.WINDOW = saved[0]
            if saved[1] is not None:
                module.RECENT = saved[1]
            for feature, column in values.items():
                v = column[offset: offset + len(val)][keep].astype(np.float64)
                score = max(average_precision_score(y, v), average_precision_score(y, -v))
                r = pd.Series(v).rank().to_numpy()
                rho = np.nan_to_num(np.abs([np.corrcoef(r, ranks28[:, j])[0, 1] for j in range(len(base28))]))
                rows.append({"window_h": hours, "module": name, "feature": feature, "auprc_univariate": score,
                             "lift_vs_base": score / y.mean(), "median_pos": float(np.median(v[y])),
                             "median_neg": float(np.median(v[~y])), "max_abs_corr_28": float(rho.max()),
                             "most_similar_28": base28[int(rho.argmax())]})
        print(f"W = {hours:.0f} h xong ({time.monotonic() - t0:.0f} s)", flush=True)
    table = pd.DataFrame(rows)
    stem = args.dataset.lower().replace("-", "_")
    table.to_csv(OUT / f"window_sensitivity_{stem}.csv", index=False)
    print(table.pivot_table(index="feature", columns="window_h", values="lift_vs_base").round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
