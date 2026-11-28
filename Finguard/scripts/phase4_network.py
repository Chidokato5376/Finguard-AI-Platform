"""FA 2.0 Phase 4 — chạy Rapid Fund Dispersion Engine trên val và đối chiếu với nhãn vụ rửa tiền thật.

Dữ liệu: toàn bộ val (mọi kênh; bỏ tự chuyển) của bộ chọn. Điểm mô hình: điểm val của mô hình
được chọn ở Phase 3 (không học lại). Hiệu chỉnh xác suất học trên val-chọn (nửa đầu, theo thời
gian); chỉ báo rủi ro mạng lưới được KIỂM ĐỊNH trên các mạng con bắt đầu trong val-báo-cáo.
Test KHÔNG được đọc.

    python -X utf8 scripts/phase4_network.py --dataset HI-Medium
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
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

from src.data.loaders import parse_amlworld_patterns  # noqa: E402
from src.data.scenarios.fx import to_usd  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402
from src.network import detect  # noqa: E402
from src.network.graph import TemporalGraph, load_config  # noqa: E402
from src.network.scoring import fit_calibrator, noisy_or, structural_size  # noqa: E402

DATASETS = {"HI-Medium": ("processed_hi_medium", "HI-Medium"), "HI-Small": ("processed_aml_v2", "HI-Small")}
OUT = ROOT / "reports" / "phase_04_network_engine"
TARGETS = {"FAN_IN": {"FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER"},
           "FAN_OUT": {"FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"},
           "RELAY": {"GATHER-SCATTER", "SCATTER-GATHER", "STACK", "CYCLE", "RANDOM"},
           "GATHER_SCATTER": {"GATHER-SCATTER"},
           "CHAIN": {"STACK", "SCATTER-GATHER", "GATHER-SCATTER", "CYCLE", "RANDOM"}}
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("phase4")


def rss_gb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 1e9


def ap(y, s) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def evaluate(subs: list[dict], g: TemporalGraph, label: np.ndarray, pattern: np.ndarray, attempt: np.ndarray,
             kinds=None, alert: np.ndarray | None = None) -> dict:
    """Đối chiếu các mạng con với nhãn giao dịch & vụ thật (chỉ để kiểm định, engine không đọc nhãn)."""
    p_edge = float(label.mean())
    out = {}
    for kind in kinds or sorted({s["type"] for s in subs}):
        part = [s for s in subs if s["type"] == kind]
        if not part:
            out[kind] = {"n_subgraphs": 0}
            continue
        has, major, chance, match, covered, new_hit, new_edges = [], [], [], [], set(), [], set()
        for s in part:
            lab = label[s["eids"]]
            if alert is not None:
                fresh = lab & ~alert[s["eids"]]
                new_hit.append(fresh.any())
                new_edges |= set(s["eids"][fresh].tolist())
            has.append(lab.any())
            major.append(lab.mean() >= 0.5)
            chance.append(1 - (1 - p_edge) ** len(s["eids"]))
            if lab.any():
                pats = pd.Series(pattern[s["eids"]][lab])
                match.append(pats.value_counts().index[0] in TARGETS[kind])
                covered |= set(attempt[s["eids"]][lab][attempt[s["eids"]][lab] >= 0].tolist())
        target_attempts = pd.Series(attempt[(attempt >= 0) & np.isin(pattern, list(TARGETS[kind]))]).value_counts()
        target_attempts = set(target_attempts.index[target_attempts >= 2])
        out[kind] = {
            "n_subgraphs": len(part), "median_accounts": float(np.median([s["n_accounts"] for s in part])),
            "median_tx": float(np.median([s["n_tx"] for s in part])),
            "share_with_laundering": float(np.mean(has)), "chance_share_same_size": float(np.mean(chance)),
            "lift_vs_chance": float(np.mean(has) / max(np.mean(chance), 1e-12)),
            "share_majority_laundering": float(np.mean(major)),
            "typology_match_among_hits": float(np.mean(match)) if match else float("nan"),
            "target_attempts_in_graph": len(target_attempts),
            "target_attempt_recall": len(covered & target_attempts) / max(len(target_attempts), 1),
        }
        if alert is not None:
            out[kind]["share_with_unalerted_laundering"] = float(np.mean(new_hit))
            out[kind]["unalerted_laundering_tx_found"] = len(new_edges)
    return out


def raw_relay_summary(g: TemporalGraph, links: pd.DataFrame, label: np.ndarray, min_links: int) -> dict:
    """RELAY KHÔNG neo cảnh báo, tính vectơ: mỗi tài khoản có ≥ min_links liên kết là một mạng con."""
    p_edge = float(label.mean())
    both = pd.concat([links[["node", "in_eid"]].rename(columns={"in_eid": "eid"}),
                      links[["node", "out_eid"]].rename(columns={"out_eid": "eid"})]).drop_duplicates()
    both["lab"] = label[both["eid"].to_numpy()]
    n_links = links.groupby("node").size()
    agg = both.groupby("node").agg(n_tx=("eid", "size"), has=("lab", "any"))
    agg = agg[agg.index.isin(n_links.index[n_links >= min_links])]
    chance = 1 - (1 - p_edge) ** agg["n_tx"]
    return {"n_subgraphs": int(len(agg)), "share_with_laundering": float(agg["has"].mean()),
            "chance_share_same_size": float(chance.mean()),
            "lift_vs_chance": float(agg["has"].mean() / max(chance.mean(), 1e-12))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HI-Medium", choices=sorted(DATASETS))
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    folder, raw = DATASETS[args.dataset]
    processed = ROOT / "data" / folder
    stem = args.dataset.lower().replace("-", "_")
    perf = {"rss_start_gb": rss_gb()}

    # ---- dữ liệu, điểm mô hình, hiệu chỉnh
    t0 = time.perf_counter()
    val = read_split(processed / "amlworld_val.parquet",
                     ["account_id", "counterparty_id", "timestamp", "amount", "currency", "channel", "label",
                      "laundering_pattern", "eval_universe"])
    rates = json.loads((processed / "scenarios" / "fx_rates.json").read_text(encoding="utf-8"))["rates"]
    usd = to_usd(val["amount"].to_numpy(), val["currency"], rates)
    p3 = json.loads((ROOT / "reports/phase_03_detection" / f"phase3_{stem}.json").read_text(encoding="utf-8"))
    chosen = p3["selection"]["chosen"]
    gbdt = {"M0s": "G_M0s", "M1s": "G_M0s+RT", "M2s": "G_M2s"}[chosen]
    score = np.load(ROOT / "reports/phase_03_detection/scores" / args.dataset / f"{gbdt}.npy").astype(np.float64)
    universe = val["eval_universe"].fillna(True).astype(bool).to_numpy()
    y_row = val["label"].astype(bool).to_numpy()
    order = np.flatnonzero(universe)[np.argsort(val["timestamp"].to_numpy()[universe], kind="stable")]
    sel = order[: len(order) // 2]
    boundary = val["timestamp"].iloc[order[len(order) // 2]]
    calibrator = fit_calibrator(score[sel], y_row[sel])
    prob = np.where(universe, calibrator.predict(score), 0.0)
    score_for_seed = np.where(universe, score, np.nan)
    perf["load_seconds"] = time.perf_counter() - t0

    # ---- nhãn vụ (chỉ để kiểm định)
    pats = parse_amlworld_patterns(ROOT.parents[1] / f"{raw}_Patterns.txt")
    keys = ["account_id", "counterparty_id", "timestamp", "amount"]
    pos = val.loc[y_row, keys].copy()
    pos["account_id"], pos["counterparty_id"] = pos["account_id"].astype(str), pos["counterparty_id"].astype(str)
    pos["_row"] = pos.index
    merged = pos.merge(pats[keys + ["pattern_id"]].drop_duplicates(keys), on=keys, how="left")
    attempt_row = np.full(len(val), -1, dtype=np.int64)
    attempt_row[merged["_row"].to_numpy()] = merged["pattern_id"].fillna(-1).astype(np.int64).to_numpy()

    # ---- đồ thị
    t0 = time.perf_counter()
    g = TemporalGraph.from_frame(val, usd=usd, score=score_for_seed, drop_self_loops=cfg["graph"]["drop_self_loops"])
    perf["graph_build_seconds"] = time.perf_counter() - t0
    perf["rss_after_graph_gb"] = rss_gb()
    rows = g.edges["row"].to_numpy()
    label, pattern = y_row[rows], val["laundering_pattern"].astype(object).fillna("").astype(str).to_numpy()[rows]
    attempt, prob_e = attempt_row[rows], prob[rows]
    log.info("Đồ thị: %d tài khoản, %d giao dịch (%d rửa tiền), dựng %.1f s, RSS %.1f GB", len(g.nodes), len(g.edges),
             int(label.sum()), perf["graph_build_seconds"], perf["rss_after_graph_gb"])

    # ---- phát hiện
    timings = {}
    t0 = time.perf_counter()
    subs = detect.run(g, cfg, timings)
    perf["detect_total_seconds"] = time.perf_counter() - t0
    perf["rss_after_detect_gb"] = rss_gb()
    perf.update({(k if k in ("n_links", "n_alert_edges", "anchored") else f"stage_{k}_seconds"): v
                 for k, v in timings.items()})
    log.info("Mạng con: %d (%s) trong %.0f s", len(subs), pd.Series([s["type"] for s in subs]).value_counts().to_dict(),
             perf["detect_total_seconds"])

    # ---- chỉ báo rủi ro mạng lưới
    for s in subs:
        p = prob_e[s["eids"]]
        s["nri_model"] = noisy_or(p, cfg["scoring"]["top_k_edges"])
        s["max_edge_prob"] = float(p.max())
        s["structural_size"] = structural_size(s)
        lab = label[s["eids"]]
        s["n_laundering_tx"] = int(lab.sum())
        s["dominant_pattern"] = (pd.Series(pattern[s["eids"]][lab]).value_counts().index[0] if lab.any() else "")
        s["period"] = "report" if pd.Timestamp(s["start"], unit="s") >= boundary else "select"
    alert = np.zeros(len(g.edges), dtype=bool)
    alert[detect.seed_edges(g, cfg["chain"])] = True
    quality = evaluate(subs, g, label, pattern, attempt, alert=alert)
    found_all = set()
    for s in subs:
        found_all |= set(s["eids"][label[s["eids"]] & ~alert[s["eids"]]].tolist())
    coverage = {"laundering_tx_in_graph": int(label.sum()), "alerted_laundering_tx": int((label & alert).sum()),
                "unalerted_laundering_tx_found_by_subgraphs": len(found_all),
                "alert_edges": int(alert.sum()), "alert_precision": float(label[alert].mean()),
                "tx_in_subgraphs_not_alerted": int(len(set(np.concatenate([s["eids"] for s in subs])) - set(np.flatnonzero(alert)))) if subs else 0}

    nri_eval = {}
    rep = [s for s in subs if s["period"] == "report"]
    for kind in ["ALL"] + sorted({s["type"] for s in rep}):
        part = rep if kind == "ALL" else [s for s in rep if s["type"] == kind]
        yk = np.array([s["n_laundering_tx"] > 0 for s in part])
        if len(part) < 20 or yk.sum() == 0:
            continue
        nri = np.array([s["nri_model"] for s in part])
        top = np.argsort(-nri, kind="stable")[:50]
        nri_eval[kind] = {
            "n": len(part), "positive_share": float(yk.mean()),
            "auprc_nri_model": ap(yk, nri), "auprc_max_edge_prob": ap(yk, np.array([s["max_edge_prob"] for s in part])),
            "auprc_structural_only": ap(yk, np.array([s["structural_size"] for s in part])),
            "precision@50_nri": float(yk[top].mean())}

    # ---- độ nhạy ngưỡng (chỉ bộ phát hiện rẻ)
    sensitivity = []
    if not args.no_sensitivity:
        for side in ("in", "out"):
            for hours in (24, 72):
                for k in (3, 5, 8):
                    c = copy.deepcopy(cfg[f"fan_{side}"])  # chế độ KHÔNG neo cảnh báo
                    c.update(window_hours=hours, min_partners=k)
                    part = [detect.to_subgraph(g, p) for p in detect.fan_patterns(g, side, c)]
                    ev = evaluate(part, g, label, pattern, attempt, kinds=[f"FAN_{side.upper()}"])[f"FAN_{side.upper()}"]
                    sensitivity.append({"detector": f"FAN_{side.upper()}", "window_hours": hours, "min_partners": k, **ev})
        for hold in (24, 72):
            c = copy.deepcopy(cfg["relay"])
            c["max_hold_hours"] = hold
            ev = raw_relay_summary(g, detect.relay_links(g, c), label, c["min_links"])
            sensitivity.append({"detector": "RELAY", "window_hours": hold, "min_partners": c["min_links"], **ev})

    # ---- ghi kết quả
    catalog = pd.DataFrame([{
        "id": s["id"], "type": s["type"], "hub": s["hub"], "period": s["period"],
        "start": pd.Timestamp(s["start"], unit="s"), "end": pd.Timestamp(s["end"], unit="s"),
        "n_accounts": s["n_accounts"], "n_tx": s["n_tx"], "usd_total": round(s["usd_total"], 2),
        "nri_model": round(s["nri_model"], 5), "max_edge_prob": round(s["max_edge_prob"], 5),
        "structural_size": s["structural_size"], "n_laundering_tx": s["n_laundering_tx"],
        "dominant_pattern": s["dominant_pattern"], "metrics": json.dumps(s["metrics"], ensure_ascii=False)}
        for s in subs])
    catalog.to_csv(OUT / f"subgraph_catalog_{stem}.csv.gz", index=False, compression="gzip")
    examples = {}
    for kind in sorted({s["type"] for s in rep}):
        best = sorted([s for s in rep if s["type"] == kind], key=lambda s: -s["nri_model"])[:2]
        examples[kind] = []
        for s in best:
            e = g.edges.iloc[s["eids"]].sort_values("t").head(12)
            examples[kind].append({
                "id": s["id"], "hub": s["hub"], "nri_model": round(s["nri_model"], 4), "metrics": s["metrics"],
                "n_laundering_tx_validation_only": s["n_laundering_tx"], "dominant_pattern": s["dominant_pattern"],
                "roles": dict(list(s["roles"].items())[:12]),
                "transactions": [{"time": str(pd.Timestamp(r.t, unit="s")), "from": g.name(r.src), "to": g.name(r.dst),
                                  "usd": round(r.usd, 2), "channel": r.channel} for r in e.itertuples()]})
    perf.update({"rss_peak_gb_approx": max(v for k, v in perf.items() if k.startswith("rss") and isinstance(v, float)),
                 "n_nodes": len(g.nodes), "n_edges": len(g.edges), "n_subgraphs": len(subs)})
    (OUT / f"phase4_{stem}.json").write_text(json.dumps({
        "dataset": args.dataset, "model_scores": f"{chosen} ({gbdt})", "config": cfg,
        "report_boundary": str(boundary), "edge_laundering_rate": float(label.mean()),
        "quality": quality, "coverage": coverage, "nri_evaluation_report_period": nri_eval, "sensitivity": sensitivity,
        "performance": perf, "examples": examples}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info("Xong. %s", json.dumps(perf, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
