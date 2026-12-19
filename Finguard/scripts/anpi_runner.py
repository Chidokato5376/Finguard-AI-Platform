"""Chạy ANPI 1.1 cho MỘT kỳ dự báo. Tệp này chạy bằng Python của môi trường ANPI, không phải của FinGuard.

Vào:  <kỳ>/events.csv, confirmed.csv, input.json   (do src/forecast/bridge.py ghi, không có nhãn rửa tiền)
Ra:   <kỳ>/forecast.json  danh sách cụm và tài khoản kèm điểm XẾP HẠNG (không phải xác suất)

    <anpi_runtime>/.venv/Scripts/python.exe scripts/anpi_runner.py --anpi <anpi-1.1-fg> --period <thư mục kỳ>
"""

from __future__ import annotations

import argparse
import calendar
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
import numpy as np  # noqa: E402

DAY = 86400.0
SOURCE = "finguard"
MAPPING = {SOURCE: {"timezone": "UTC",
                    "map": {"src": "src", "dst": "dst", "event_time": "t", "observed_time": "t",
                            "weight": "amount_usd", "event_id": "txid"},
                    "defaults": {"edge_type": "transfer", "src_type": "account", "dst_type": "account",
                                 "directed": True}}}


def epoch(text: str) -> float:
    return float(calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anpi", required=True)
    ap.add_argument("--period", required=True)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--scenarios", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-candidates", default="as_of", choices=("as_of", "before_pair"))
    ap.add_argument("--feature-set", default="log_days", choices=("v1.1", "log_days"))
    ap.add_argument("--train-windows", type=int, default=2)
    a = ap.parse_args()
    anpi_home, period = Path(a.anpi), Path(a.period)
    sys.path[:0] = [str(anpi_home), str(anpi_home / "experiments/v1_2/netsim_eval")]

    import harness as hn
    from anpi import __version__
    from anpi.system import ANPISystem
    from anpi.aml import netsim
    from anpi.aml.emergence import EmergenceConfig, detect_forming_clusters
    from anpi.aml.proximity import EdgeArrays
    from anpi.aml.seeds import SeedRegistry
    from anpi.aml.counterparties import CounterpartyConfig, rank_accounts
    from anpi.config import Settings

    t0 = time.monotonic()
    meta = json.loads((period / "input.json").read_text(encoding="utf-8"))
    as_of = epoch(meta["as_of"])
    work = period / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    s = ANPISystem(Settings(db_path=str(work / "anpi.sqlite"), artifact_dir=str(work / "artifacts"),
                            observed_time_policy="event_time", memory_budget_mb=1 << 20,
                            naive_time_policy="reject", allow_self_loops=False, source_mappings=MAPPING))
    with (period / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    accepted = quarantined = 0
    for i in range(0, len(rows), 50_000):
        r = s.ingestion.ingest_records(rows[i:i + 50_000], source=SOURCE, actor="finguard_bridge",
                                       trust_observed_time=True)
        accepted += r.n_accepted
        quarantined += r.n_quarantined
    if accepted != len(rows) or quarantined:
        raise SystemExit(f"ANPI chỉ nhận {accepted}/{len(rows)} giao dịch, cách ly {quarantined}")
    with (period / "confirmed.csv").open(newline="", encoding="utf-8") as f:
        conf = [{"node_id": r["account"], "flag": "confirmed", "known_at": epoch(r["confirmed_at"])}
                for r in csv.DictReader(f)]
    if conf:
        SeedRegistry(s).add_many(conf, source="finguard_approved_cases", actor="finguard_bridge")
    t_ingest = time.monotonic() - t0

    # 1. Cụm đang hình thành, và mô phỏng xem cụm nào còn chuyển tiếp tiền ra ngoài
    snap = s.temporal_graph(as_of).snapshot(as_of)
    ea = EdgeArrays.from_snapshot(snap)
    found = detect_forming_clusters(snap, SeedRegistry(s).seeds_at(as_of), EmergenceConfig())["clusters"]
    idx = [[ea.index[m] for m in c["members"]] for c in found]
    cfg = netsim.NetSimConfig(local_candidates=a.local_candidates)
    fit = netsim.fit(ea, as_of, cfg)
    recent = ea.time > as_of - hn.FLOW_WINDOW
    prefix = {"src": ea.src[recent], "dst": ea.dst[recent], "time": ea.time[recent], "amount": ea.amount[recent]}
    grow = np.zeros((a.scenarios, len(found)))
    for k in range(a.scenarios):
        sim = netsim.simulate(fit, a.horizon, a.seed * 100003 + k, None, cfg)
        e = {"src": sim["src"].astype(int), "dst": sim["dst"].astype(int), "time": sim["time"].astype(float),
             "amount": sim["amount"].astype(float)}
        e["flow"] = hn.horizon_flows(prefix, e)
        if found:
            grow[k] = hn.cluster_outcomes(idx, e, True)["new"]
    clusters = [{"members": c["members"], "scenarios_expanding": float((grow[:, i] > 0).mean()),
                 "mean_new": float(grow[:, i].mean()), "confirmed": c["confirmed_seeds"],
                 "patterns": c["n_patterns"], "daily_patterns": c["daily_structured_events"],
                 "days_since_last_pattern": round(c["days_since_last_pattern"], 3)} for i, c in enumerate(found)]
    clusters.sort(key=lambda c: (-c["scenarios_expanding"], -c["mean_new"], -len(c["members"]), c["members"][0]))
    t_cluster = time.monotonic() - t0 - t_ingest

    # 2. Tài khoản sắp có thêm người nhận mới (phương pháp mặc định "breadth" của 1.1 kém hơn mốc nên không dùng)
    #    Chỉ học từ các cửa sổ gần nhất: dữ liệu bắt đầu 01/09 nên ở những cửa sổ đầu gần như đối tác nào cũng "mới".
    #    Không dùng cờ "thuộc mẫu cấu trúc": mẫu cấu trúc của 1.1 ngang ngẫu nhiên trên HI-Medium.
    res = rank_accounts(ea, as_of, SeedRegistry(s).seeds_at, lambda tau: set(), "learned_new_counterparties",
                        CounterpartyConfig(horizon_days=a.horizon, feature_set=a.feature_set,
                                           n_train_windows=a.train_windows))
    keep = ("new_cp_1d", "new_cp_3d", "new_cp_7d", "tx_3d", "log_cp_total", "age_days", "days_since_new")
    accounts = [{"account": r["account"], "score": r["score"], **{k: round(float(r["features"][k]), 6) for k in keep}}
                for r in res["rows"]]
    s.close()
    out = {"as_of": meta["as_of"], "horizon_days": a.horizon, "anpi_version": __version__, "layer": "simulated",
           "note": "Điểm chỉ để xếp thứ tự, không phải xác suất và không phải kết luận về rửa tiền.",
           "settings": {"scenarios": a.scenarios, "seed": a.seed, "local_candidates": a.local_candidates,
                        "feature_set": a.feature_set, "train_windows": a.train_windows},
           "beta_local": float(fit.beta), "input_sha256": meta["events_sha256"], "clusters": clusters,
           "accounts": accounts}
    (period / "forecast.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    (period / "timing.json").write_text(json.dumps({"ingest_s": round(t_ingest, 1), "clusters_s": round(t_cluster, 1),
                                                    "total_s": round(time.monotonic() - t0, 1)}), encoding="utf-8")
    print(f"{meta['as_of']}: {accepted:,} giao dịch, {len(clusters)} cụm, {len(accounts):,} tài khoản, "
          f"beta={fit.beta:.2f}, {time.monotonic() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
