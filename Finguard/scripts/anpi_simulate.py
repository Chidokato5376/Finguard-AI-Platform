"""Giai đoạn 3–4: mô phỏng quy mô mạng và kịch bản phong toả → chấm với thực tế → ghi gói cho web.

    python -X utf8 scripts/anpi_simulate.py --slice dev        # lát phát triển
    python -X utf8 scripts/anpi_simulate.py --slice confirm2   # lát xác nhận: chỉ chạy sau khi khóa PROTOCOL_SIMULATION.md
    python -X utf8 scripts/anpi_simulate.py --slice li --noon  # vòng hai: kịch bản phong toả lập lúc 12:00 như trên web
    python -X utf8 scripts/anpi_simulate.py --bundle           # kịch bản cho các tài khoản đang bị cảnh báo trên web

Không bước nào ở đây đụng tới điểm rủi ro.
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from anpi_forecast import REPORT, anpi_home, prepare  # noqa: E402
from src.forecast import bridge, simulation  # noqa: E402

PROTOCOL = REPORT / "PROTOCOL_SIMULATION.md"
PROTOCOL_2 = REPORT / "PROTOCOL_SIMULATION_2.md"
NOON = ("2022-09-09T12:00:00Z", "2022-09-10T12:00:00Z", "2022-09-11T12:00:00Z")


def run(home: Path, folder: Path, cfg: dict, force: bool, fit_at: str | None = None) -> None:
    """Chạy ANPI cho một kỳ; dùng lại kết quả cũ nếu dữ liệu vào và thiết lập không đổi."""
    meta, out, s = json.loads((folder / "input.json").read_text(encoding="utf-8")), folder / "simulation.json", cfg["simulation"]
    if out.exists() and not force:
        old = json.loads(out.read_text(encoding="utf-8"))
        st = old["settings"]
        if (old["input_sha256"], st["scenarios"], st["seed"]) == (meta["events_sha256"], s["scenarios"], s["seed"]):
            return
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    exe = home / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    subprocess.run([str(exe), "-W", "ignore", str(ROOT / "scripts/anpi_sim_runner.py"), "--anpi", str(home / "anpi-1.1-fg"),
                    "--period", str(folder), "--horizons", ",".join(str(h) for h in s["horizons"]),
                    "--freeze-horizon", str(cfg["forecast"]["horizon_days"]), "--scenarios", str(s["scenarios"]),
                    "--seed", str(s["seed"]), *(["--only-freeze", "--fit-at", fit_at] if fit_at else [])], check=True, env=env)


def read(folder: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    return (json.loads((folder / "simulation.json").read_text(encoding="utf-8")),
            pd.read_csv(folder / "freeze_accounts.csv", dtype={"account": str}),
            pd.read_csv(folder / "freeze_partners.csv", dtype={"account": str, "partner": str}))


def evaluate(cfg: dict, home: Path, name: str, force: bool) -> dict:
    work = home / "work" / name
    ev = prepare(cfg, name, work)
    limit, h = cfg["data"]["max_account_transactions"], cfg["forecast"]["horizon_days"]
    net, frz = [], []
    for t in cfg["forecast"]["origins"]:
        folder = work / f"sim_{bridge.utc(t):%Y%m%dT%H%M}"
        bridge.write_period(ev, t, limit, folder)
        run(home, folder, cfg, force)
        sim, acc, _ = read(folder)
        net += simulation.score_network(ev, sim, limit, ev["t"].max())
        frz.append(simulation.score_freeze(ev, sim["as_of"], acc, h, limit))
    return {"slice": name, "settings": sim["settings"], "anpi_version": sim["anpi_version"],
            "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() if PROTOCOL.exists() else None,
            "network_gate": simulation.network_gate(net), "freeze_gate": simulation.freeze_gate(frz),
            "network": net, "freeze": frz}


def evaluate_noon(cfg: dict, home: Path, name: str) -> dict:
    """Lập lúc 12:00. So mô hình học tới 00:00 cùng ngày (cách web đang dùng) với mô hình học tới đúng lúc lập."""
    work = home / "work" / name
    ev = prepare(cfg, name, work)
    limit, h, rows = cfg["data"]["max_account_transactions"], cfg["forecast"]["horizon_days"], {"midnight": [], "as_of": []}
    for t in NOON:
        for fit, out in rows.items():
            folder = work / f"noon_{fit}_{bridge.utc(t):%Y%m%dT%H%M}"
            bridge.write_period(ev, t, limit, folder)
            run(home, folder, cfg, True, fit_at=t if fit == "as_of" else f"{bridge.utc(t).normalize():%Y-%m-%dT%H:%M:%SZ}")
            out.append(simulation.score_range(ev, t, read(folder)[1], h, limit))
    mean = {f: {k: float(pd.Series([r[k] for r in v]).mean()) for k in ("covered", "covered_senders", "point_outside", "interval_score")}
            | {"mae": pd.DataFrame([r["mae"] for r in v]).mean().to_dict()} for f, v in rows.items()}
    return {"slice": name, "protocol_sha256": hashlib.sha256(PROTOCOL_2.read_bytes()).hexdigest() if PROTOCOL_2.exists() else None,
            "mean": mean, "periods": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slice", choices=("dev", "confirm2", "confirm3", "li"))
    ap.add_argument("--noon", action="store_true", help="kịch bản phong toả lập lúc 12:00")
    ap.add_argument("--bundle", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config/anpi_forecast.yaml").read_text(encoding="utf-8"))
    home = anpi_home(cfg)
    if a.slice and a.noon:
        s = evaluate_noon(cfg, home, a.slice)
        (REPORT / f"freeze_noon_{a.slice}.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(s["mean"], ensure_ascii=False, indent=1))
    elif a.slice:
        s = evaluate(cfg, home, a.slice, a.force)
        (REPORT / f"simulation_{a.slice}.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: s[k] for k in ("network_gate", "freeze_gate")}, ensure_ascii=False, indent=1))
    if a.bundle:
        from src.forecast import sim_bundle

        print(f"Đã ghi gói web: {sim_bundle.build(ROOT, cfg, home, run, read) / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
