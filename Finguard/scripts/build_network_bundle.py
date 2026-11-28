"""FA 2.0 Phase 5 — dựng gói mạng lưới cho web (prototype/bundle/network/).

Chạy Rapid Fund Dispersion Engine (Phase 4) trên TOÀN BỘ val HI-Medium với ĐÚNG điểm hệ thống
mà web đang hiển thị (95% phân vị GBDT 28 + 5% phân vị DRRE R7, như build_prototype_bundle.py),
neo vào giao dịch có mức 🟡 trở lên theo ngưỡng của web. Ghi:

  network/subgraphs.parquet   — một dòng mỗi mạng con (mã ổn định, loại, vai trò, số đo, chỉ báo)
  network/edges.parquet       — mọi giao dịch thuộc ít nhất một mạng con (kèm điểm, mức, nhãn kiểm chứng)
  network/membership.parquet  — mạng con ↔ giao dịch
  network/links.parquet       — liên kết nhận→chuyển SUY LUẬN giữa các giao dịch đó (heuristic)
  network/meta.json           — cấu hình, số lượng, nguồn điểm

    python -X utf8 scripts/build_network_bundle.py
"""

from __future__ import annotations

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

from src.data.scenarios.fx import to_usd  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402
from src.network import detect  # noqa: E402
from src.network.graph import TemporalGraph, load_config  # noqa: E402
from src.network.scoring import noisy_or  # noqa: E402

MEDIUM = ROOT / "data/processed_hi_medium"
SCORES = ROOT / "reports/r7/leaderboard/processed_hi_medium_val/scores"
BUNDLE = ROOT / "prototype/bundle"
OUT = BUNDLE / "network"


def main() -> int:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads((BUNDLE / "results.json").read_text(encoding="utf-8"))
    val = read_split(MEDIUM / "amlworld_val.parquet",
                     ["account_id", "counterparty_id", "timestamp", "amount", "currency", "channel", "label",
                      "laundering_pattern", "eval_universe"])
    universe = val["eval_universe"].fillna(True).astype(bool).to_numpy()

    # Điểm hệ thống y hệt web (build_prototype_bundle.py)
    g28, r7 = np.load(SCORES / "gbdt_28.npy"), np.load(SCORES / "R7.npy")
    pct = lambda s: np.searchsorted(np.sort(s[universe]), s, side="right") / universe.sum()  # noqa: E731
    w = float(results["w_drre"])
    system = (1 - w) * pct(g28) + w * pct(r7)
    th = results["thresholds"]
    level = np.where(system >= th["critical"], "critical", np.where(system >= th["medium"], "medium", "low"))
    cal = results["calibration"]
    prob = np.interp(system, cal["x"], cal["y"])

    rates = json.loads((MEDIUM / "scenarios/fx_rates.json").read_text(encoding="utf-8"))["rates"]
    usd = to_usd(val["amount"].to_numpy(), val["currency"], rates)
    g = TemporalGraph.from_frame(val, usd=usd, score=system)
    cfg = load_config()
    cfg["chain"]["seed_min_score"] = float(th["medium"])
    timings = {}
    subs = detect.run(g, cfg, timings)
    print(f"Đồ thị {len(g.nodes):,} tài khoản, {len(g.edges):,} giao dịch → {len(subs):,} mạng con "
          f"({pd.Series([s['type'] for s in subs]).value_counts().to_dict()})", flush=True)

    rows_e = g.edges["row"].to_numpy()
    prob_e = prob[rows_e]
    member = pd.DataFrame([(s["id"], int(e)) for s in subs for e in s["eids"]], columns=["subgraph_id", "eid"])
    used = np.unique(member["eid"].to_numpy())
    e = g.edges.iloc[used]
    r = e["row"].to_numpy()
    edges = pd.DataFrame({
        "eid": e["eid"].to_numpy(), "key": e["key"].to_numpy(),
        "account_id": [g.name(x) for x in e["src"]], "counterparty_id": [g.name(x) for x in e["dst"]],
        "timestamp": val["timestamp"].to_numpy()[r], "amount": val["amount"].to_numpy()[r],
        "currency": val["currency"].astype(str).to_numpy()[r], "usd": e["usd"].to_numpy().round(2),
        "channel": e["channel"].to_numpy(), "score_he_thong": system[r].astype(np.float32),
        "level": level[r], "prob": prob[r].astype(np.float32),
        "label": val["label"].astype(bool).to_numpy()[r],
        "laundering_pattern": val["laundering_pattern"].astype(object).fillna("").astype(str).to_numpy()[r],
    })
    alert = level[rows_e] != "low"
    subgraphs = pd.DataFrame([{
        "id": s["id"], "type": s["type"], "hub": s["hub"], "start": pd.Timestamp(s["start"], unit="s"),
        "end": pd.Timestamp(s["end"], unit="s"), "n_accounts": s["n_accounts"], "n_tx": s["n_tx"],
        "usd_total": round(s["usd_total"], 2), "n_alert_tx": int(alert[s["eids"]].sum()),
        "nri": round(noisy_or(prob_e[s["eids"]], cfg["scoring"]["top_k_edges"]), 5),
        "metrics": json.dumps(s["metrics"], ensure_ascii=False), "roles": json.dumps(s["roles"], ensure_ascii=False)}
        for s in subs]).sort_values("nri", ascending=False)

    links = detect.relay_links(g, cfg["relay"])
    keep = np.isin(links["in_eid"].to_numpy(), used) & np.isin(links["out_eid"].to_numpy(), used)
    links = links.loc[keep, ["in_eid", "out_eid", "hold_hours", "amount_ratio"]].reset_index(drop=True)

    edges.to_parquet(OUT / "edges.parquet", index=False, compression="zstd")
    subgraphs.to_parquet(OUT / "subgraphs.parquet", index=False, compression="zstd")
    member.to_parquet(OUT / "membership.parquet", index=False, compression="zstd")
    links.to_parquet(OUT / "links.parquet", index=False, compression="zstd")
    (OUT / "fx_rates.json").write_text(json.dumps(rates, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "meta.json").write_text(json.dumps({
        "source": "AMLWorld HI-Medium, toàn bộ tập validation (bỏ tự chuyển)",
        "score": "điểm hệ thống của web: 95% phân vị GBDT 28 + 5% phân vị DRRE R7",
        "anchor": "mạng con cấu trúc chỉ giữ khi có ≥ 1 giao dịch mức 🟡 trở lên",
        "config": cfg, "graph": {"accounts": len(g.nodes), "transactions": len(g.edges)},
        "subgraphs": subgraphs["type"].value_counts().to_dict(), "edges_exported": len(edges),
        "inferred_links": len(links), "timings_seconds": {k: v for k, v in timings.items()},
        "build_seconds": round(time.monotonic() - t0, 1)}, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"Xong trong {time.monotonic() - t0:.0f} s — {len(edges):,} giao dịch, {len(links):,} liên kết, {size:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
