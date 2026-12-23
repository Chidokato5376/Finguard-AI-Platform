"""Dự báo mạng lưới bằng ANPI 1.1: dựng dữ liệu → chạy ANPI từng kỳ → chấm với thực tế → ghi gói cho web.

    python -X utf8 scripts/anpi_forecast.py --slice dev       # lát phát triển: thử cấu hình
    python -X utf8 scripts/anpi_forecast.py --slice confirm   # lát xác nhận: chỉ chạy sau khi đã khóa PROTOCOL.md
    python -X utf8 scripts/anpi_forecast.py --slice confirm --bundle   # + ghi prototype/bundle/network_forecast/

ANPI chạy trong tiến trình và môi trường Python riêng. Không bước nào ở đây đụng tới điểm rủi ro.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.forecast import bridge, bundle, outcomes  # noqa: E402

REPORT = ROOT / "reports/anpi_integration"
SLICE_SEEDS = {"dev": 20261219, "confirm": 20261220, "confirm2": 20261221,   # confirm2: giai đoạn 3–4
               "confirm3": 20261222}                                          # confirm3, li: chạy lặp lại (vòng hai)
OTHER_DATA = {"li": ("data/processed_li_medium", 20261223)}                   # bộ dữ liệu khác, cũng chỉ train và val


def anpi_home(cfg: dict) -> Path:
    home = Path(os.environ.get("FINGUARD_ANPI_HOME") or (ROOT / cfg["runtime"]["home"])).resolve()
    if not (home / "anpi-1.1-fg").exists():
        raise SystemExit(f"Không thấy ANPI ở {home}. Xem docs/anpi-integration.md để cài.")
    return home


def prepare(cfg: dict, name: str, work: Path) -> pd.DataFrame:
    """Dựng lát dữ liệu (một lần), lưu trong thư mục chạy của ANPI. Nhãn để ở tệp khác, ANPI không nhận."""
    f = work / "view.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = cfg["data"]
    folder = ROOT / OTHER_DATA.get(name, (d["processed_dir"],))[0]
    df = bridge.load_transactions(folder, d["splits"])
    first = min(cfg["forecast"]["origins"], key=str)
    banks: dict[str, set[str]] = {}
    if name in OTHER_DATA:
        banks[name] = bridge.pick_banks(df, first, d["target_transactions_before_first_origin"], OTHER_DATA[name][1],
                                        d["max_bank_share"])
    for s in SLICE_SEEDS if name in SLICE_SEEDS else ():                              # các lát không chung ngân hàng nào
        banks[s] = bridge.pick_banks(df, first, d["target_transactions_before_first_origin"], SLICE_SEEDS[s],
                                     d["max_bank_share"], exclude=set().union(*banks.values()))
        if s == name:
            break
    rates = json.loads((folder / "scenarios/fx_rates.json").read_text(encoding="utf-8"))["rates"]
    ev, labels = bridge.build_view(df, banks[name], rates)
    work.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(f, index=False)
    labels.to_parquet(work / "labels_for_evaluation_only.parquet", index=False)
    (work / "banks.json").write_text(json.dumps(sorted(banks[name])), encoding="utf-8")
    print(f"Lát {name}: {len(banks[name])} ngân hàng, {len(ev):,} giao dịch, "
          f"{pd.unique(pd.concat([ev.src, ev.dst])).size:,} tài khoản", flush=True)
    return ev


def run_period(cfg: dict, ev: pd.DataFrame, as_of, work: Path, home: Path, local: str, confirmed: Path | None,
               force: bool) -> dict:
    fc, limit = cfg["forecast"], cfg["data"]["max_account_transactions"]
    folder = work / f"{bridge.utc(as_of):%Y%m%dT%H%M}_{local}"
    meta = bridge.write_period(ev, as_of, limit, folder, bridge.load_confirmed(confirmed, as_of))
    out = folder / "forecast.json"
    want = {"scenarios": fc["scenarios"], "seed": fc["seed"], "local_candidates": local, "feature_set": fc["feature_set"],
            "train_windows": fc["train_windows"]}
    if out.exists() and not force:
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["input_sha256"] == meta["events_sha256"] and old["settings"] == want:
            return old
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    exe = home / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    subprocess.run([str(exe), "-W", "ignore", str(ROOT / "scripts/anpi_runner.py"), "--anpi", str(home / "anpi-1.1-fg"),
                    "--period", str(folder), "--horizon", str(fc["horizon_days"]), "--scenarios", str(fc["scenarios"]),
                    "--seed", str(fc["seed"]), "--local-candidates", local, "--feature-set", fc["feature_set"],
                    "--train-windows", str(fc["train_windows"])], check=True, env=env)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slice", choices=("dev", "confirm"), required=True)
    ap.add_argument("--local-candidates", choices=("as_of", "before_pair"), default=None)
    ap.add_argument("--confirmed", type=Path, default=None, help="CSV vụ đã duyệt: account, confirmed_at, approved_by")
    ap.add_argument("--bundle", action="store_true", help="chạy thêm kỳ hiện tại và ghi gói cho web")
    ap.add_argument("--force", action="store_true", help="chạy lại ANPI dù đã có kết quả")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config/anpi_forecast.yaml").read_text(encoding="utf-8"))
    home = anpi_home(cfg)
    local = a.local_candidates or cfg["forecast"]["local_candidates"]
    work = home / "work" / a.slice
    ev = prepare(cfg, a.slice, work)
    limit, h = cfg["data"]["max_account_transactions"], cfg["forecast"]["horizon_days"]
    end = ev["t"].max()
    periods = []
    for t in [*cfg["forecast"]["origins"], *([cfg["forecast"]["current"]] if a.bundle else [])]:
        fcst = run_period(cfg, ev, t, work, home, local, a.confirmed, a.force)
        done = bridge.utc(t) + pd.Timedelta(days=h) <= end
        periods.append({"forecast": fcst, "scored": outcomes.score_period(ev, fcst, limit, done)})
    evaluated = [p["scored"]["metrics"] for p in periods if p["scored"]["metrics"]]
    summary = {"slice": a.slice, "local_candidates": local, "horizon_days": h, "scenarios": cfg["forecast"]["scenarios"],
               "beta": [p["forecast"]["beta_local"] for p in periods], "periods": evaluated,
               "gate": outcomes.gate(evaluated)}
    proto = REPORT / "PROTOCOL.md"
    summary["protocol_sha256"] = hashlib.sha256(proto.read_bytes()).hexdigest() if proto.exists() else None
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"summary_{a.slice}_{local}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["gate"], ensure_ascii=False, indent=1))
    if a.bundle:
        size = bundle.write(ROOT / "prototype/bundle/network_forecast", cfg, ev, periods, summary)
        print(f"Đã ghi gói web: {size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
