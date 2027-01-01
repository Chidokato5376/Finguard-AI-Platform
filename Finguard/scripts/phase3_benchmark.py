"""FA 2.0 Phase 3 — Detection Engine benchmark M0–M4, ablation, đánh giá theo kiểu hình, SHAP.

NGUYÊN TẮC (đặt TRƯỚC khi xem kết quả):
  * Học trên train (vũ trụ chấm điểm). Val chia đôi theo thời gian: val-chọn (nửa đầu) dùng để
    chọn mọi thứ — trọng số trộn DRRE, ngưỡng 🔴/🟡, cấu hình cuối; val-báo-cáo (nửa sau) chỉ để
    báo cáo. Test KHÔNG được đọc.
  * GBDT cùng cấu hình M0 (HistGradientBoosting 200 vòng, class_weight=balanced, không dừng
    sớm, seed 42). DRRE R7 KHÔNG huấn luyện lại — dùng điểm val đã chấm sẵn (nối trạng thái).
  * Quy tắc chọn mô hình cuối: trong các cấu hình KHÔNG có rò rỉ đã biết, chọn AUPRC val-chọn
    cao nhất; nếu hơn cấu hình đơn giản hơn kế tiếp < 0,005 thì chọn bản đơn giản hơn.
    Ứng viên không rò rỉ = M0s, M1s, M2s. M3s/M4s KHÔNG thuộc nhóm này: chúng trộn điểm DRRE R7,
    mà DRRE R7 được học trên đủ 14 cột gốc phụ thuộc thứ tự dòng cùng phút (đã kiểm từ
    feature_columns của checkpoint). Bản cài đặt đầu tiên của quy tắc lỡ xếp M3s/M4s vào nhóm
    strict; đã sửa và ghi lại trong final_model_selection.md.

    python -X utf8 scripts/phase3_benchmark.py fit  --dataset HI-Medium
    python -X utf8 scripts/phase3_benchmark.py eval --dataset HI-Medium
    python -X utf8 scripts/phase3_benchmark.py shap --dataset HI-Medium
"""

from __future__ import annotations

import argparse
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

from src.data.scenarios import REGISTRY  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402

DATASETS = {
    "HI-Medium": {"dir": "processed_hi_medium", "raw": "HI-Medium",
                  "drre": ("R7", ROOT / "reports/r7/leaderboard/processed_hi_medium_val/scores/R7.npy"),
                  "stored_gbdt": ROOT / "reports/r7/leaderboard/processed_hi_medium_val/scores/gbdt_28.npy",
                  "stored_auprc": 0.5942},
    "HI-Small": {"dir": "processed_aml_v2", "raw": "HI-Small",
                 "drre": ("R5", ROOT / "reports/leaderboard/processed_aml_v2_val/scores/R5.npy"),
                 "stored_gbdt": ROOT / "reports/leaderboard/processed_aml_v2_val/scores/gbdt_28.npy",
                 "stored_auprc": None},
}
OUT = ROOT / "reports" / "phase_03_detection"
MODELS = ROOT / "models" / "fa2_phase3"
SEED = 42
KS = (100, 500, 1000, 2000)
W_GRID = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("phase3")

# ---------------------------------------------------------------- nhóm đặc trưng
# Gói web nay dùng M2s (42 cột = 18 gốc strict + 10 kịch bản + 14 mạng lưới): bỏ cột mạng lưới, đổi cột strict về tên gốc
# để lấy lại đúng 28 cột của M0.
_RFD = {f for m in ("rfd_fan_in", "rfd_fan_out", "rfd_rapid_transfer", "rfd_intermediary") for f in REGISTRY[m].FEATURES}
BASE28 = [f.removeprefix("bs_") for f in json.loads((ROOT / "prototype/bundle/results.json").read_text(encoding="utf-8"))
          ["features"] if f not in _RFD]
assert len(BASE28) == len(set(BASE28)) == 28
SC10 = [f for f in BASE28 if any(f in REGISTRY[m].FEATURES for m in ("mule_chain", "cross_bank_fx", "cycle"))]
BASE18 = [f for f in BASE28 if f not in SC10]
STRICT = {f.removeprefix("bs_"): f for f in REGISTRY["base_strict"].FEATURES}
BASE18S = [STRICT.get(f, f) for f in BASE18]
FI = list(REGISTRY["rfd_fan_in"].FEATURES)
FO = list(REGISTRY["rfd_fan_out"].FEATURES)
RT = [f for f in REGISTRY["rfd_rapid_transfer"].FEATURES if f != "rrt_s_log_hold_last_min_w"]  # trùng mc_log_min_since_in
INT = list(REGISTRY["rfd_intermediary"].FEATURES)


def gbdt_sets() -> dict[str, list[str]]:
    sets = {}
    for tag, base in (("", BASE18), ("s", BASE18S)):
        m0 = base + SC10
        sets.update({
            f"G_base18{tag}": base, f"G_M0{tag}": m0, f"G_M0{tag}+FI": m0 + FI, f"G_M0{tag}+FO": m0 + FO,
            f"G_M0{tag}+RT": m0 + RT, f"G_M0{tag}+INT": m0 + INT,
            f"G_M2{tag}": m0 + FI + FO + INT, f"G_M4{tag}": m0 + FI + FO + RT + INT,
        })
    return sets


# Cấu hình theo đặc tả: tên → (mô hình GBDT, có trộn DRRE?)
CONFIGS = {
    "M0": ("G_M0", False), "M1": ("G_M0+RT", False), "M2": ("G_M2", False), "M3": ("G_M0", True),
    "M4": ("G_M4", True),
    "M0s": ("G_M0s", False), "M1s": ("G_M0s+RT", False), "M2s": ("G_M2s", False), "M3s": ("G_M0s", True),
    "M4s": ("G_M4s", True),
}
DESCRIPTION = {
    "M0": "GBDT 28 hiện tại", "M1": "M0 + Rapid Transfer (6)", "M2": "M0 + Graph: FAN-IN, FAN-OUT, Intermediary (14)",
    "M3": "M0 ⊕ DRRE (trộn thứ hạng)", "M4": "GBDT(M0 + RFD 20) ⊕ DRRE",
}


def load_frames(dataset: str, columns: list[str]):
    processed = ROOT / "data" / DATASETS[dataset]["dir"]
    meta = ["label", "eval_universe", "laundering_pattern", "timestamp"]
    train = read_split(processed / "amlworld_train.parquet", columns + ["label", "eval_universe"])
    val = read_split(processed / "amlworld_val.parquet", columns + meta + ["account_id", "counterparty_id", "amount"])
    return train, val


# ---------------------------------------------------------------- fit
def cmd_fit(args) -> None:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    sets = gbdt_sets()
    if args.only:
        sets = {k: v for k, v in sets.items() if k in args.only.split(",")}
    score_dir = OUT / "scores" / args.dataset
    model_dir = MODELS / args.dataset
    score_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in sets.items()
            if not ((score_dir / f"{k}.npy").exists() and json.loads((score_dir / f"{k}.json").read_text())["features"] == v)}
    if not todo:
        log.info("Mọi mô hình đã có điểm.")
        return
    columns = list(dict.fromkeys(c for v in todo.values() for c in v))
    train, val = load_frames(args.dataset, columns)
    keep = train["eval_universe"].fillna(True).astype(bool).to_numpy()
    y = train.loc[keep, "label"].astype(bool).to_numpy()
    log.info("train %d dòng (%d dương); val %d dòng", int(keep.sum()), int(y.sum()), len(val))
    for name, features in todo.items():
        started = time.monotonic()
        model = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", early_stopping=False,
                                               random_state=SEED)
        model.fit(train.loc[keep, features].to_numpy(np.float32), y)
        fit_s = time.monotonic() - started
        x_val = val[features].to_numpy(np.float32)
        started = time.monotonic()
        scores = model.predict_proba(x_val)[:, 1].astype(np.float32)
        pred_s = time.monotonic() - started
        np.save(score_dir / f"{name}.npy", scores)
        (score_dir / f"{name}.json").write_text(json.dumps({
            "features": features, "fit_seconds": round(fit_s, 1), "predict_seconds_val": round(pred_s, 2),
            "val_rows": len(val), "predict_us_per_tx": round(1e6 * pred_s / len(val), 3)}), encoding="utf-8")
        joblib.dump(model, model_dir / f"{name.replace('+', '_')}.joblib", compress=3)
        log.info("%s: %d cột, học %.0f s, chấm %.1f s", name, len(features), fit_s, pred_s)


# ---------------------------------------------------------------- đánh giá
def ap(y, s) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def percentile(scores: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """Phân vị của điểm trong toàn vũ trụ val (biến đổi đơn điệu, không dùng nhãn)."""
    ref = np.sort(scores[universe])
    return np.searchsorted(ref, scores, side="right") / len(ref)


def threshold_rules(y: np.ndarray, s: np.ndarray) -> dict:
    """Ngưỡng chọn trên val-chọn: 🔴 = F1 tốt nhất, 🟡 = đạt recall 70%."""
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (k + y.sum())
    k_crit = int(np.argmax(f1)) + 1
    k_med = int(np.searchsorted(tp, 0.70 * y.sum())) + 1
    return {"critical": float(s[order[k_crit - 1]]), "medium": float(s[order[k_med - 1]])}


def at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    flag = s >= t
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    precision = tp / max(flag.sum(), 1)
    recall = tp / max(y.sum(), 1)
    return {"alerts": int(flag.sum()), "alert_share": float(flag.mean()), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12), "fpr": fp / max((~y).sum(), 1),
            "tp": tp, "fp": fp, "fn": int(y.sum()) - tp, "tn": int((~y).sum()) - fp}


def metrics(y: np.ndarray, s: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score

    order = np.argsort(-s, kind="stable")
    out = {"auprc": ap(y, s), "roc_auc": float(roc_auc_score(y, s))}
    for k in KS:
        hit = int(y[order[:k]].sum())
        out[f"precision@{k}"] = hit / k
        out[f"recall@{k}"] = hit / max(int(y.sum()), 1)
    return out


def attempt_table(dataset: str, val: pd.DataFrame) -> pd.Series:
    """Với mỗi dòng dương của val: 'trọn trong val' / 'trải nhiều split' / 'UNSPECIFIED'."""
    from src.data.loaders import parse_amlworld_patterns

    pats = parse_amlworld_patterns(ROOT.parents[1] / f"{DATASETS[dataset]['raw']}_Patterns.txt")
    span = pats.groupby("pattern_id")["timestamp"].agg(["min", "max"])
    lo, hi = val["timestamp"].min(), val["timestamp"].max()
    inside = (span["min"] >= lo) & (span["max"] <= hi)
    pats = pats.assign(scope=pats["pattern_id"].map(inside).map({True: "trọn trong val", False: "trải nhiều split"}))
    pos = val.loc[val["label"].astype(bool), ["account_id", "counterparty_id", "timestamp", "amount"]].copy()
    pos["account_id"] = pos["account_id"].astype(str)
    pos["counterparty_id"] = pos["counterparty_id"].astype(str)
    pos["_row"] = pos.index
    keys = ["account_id", "counterparty_id", "timestamp", "amount"]
    merged = pos.merge(pats[keys + ["scope"]].drop_duplicates(keys), on=keys, how="left")
    scope = pd.Series("âm", index=val.index, dtype=object)
    scope.loc[merged["_row"].to_numpy()] = merged["scope"].fillna("UNSPECIFIED").to_numpy()
    return scope


def cmd_eval(args) -> None:
    cfg = DATASETS[args.dataset]
    score_dir = OUT / "scores" / args.dataset
    sets = gbdt_sets()
    processed = ROOT / "data" / cfg["dir"]
    val = read_split(processed / "amlworld_val.parquet",
                     ["label", "eval_universe", "laundering_pattern", "timestamp", "account_id", "counterparty_id",
                      "amount"])
    universe = val["eval_universe"].fillna(True).astype(bool).to_numpy()
    y_all = val["label"].astype(bool).to_numpy()
    raw = {k: np.load(score_dir / f"{k}.npy").astype(np.float64) for k in sets if (score_dir / f"{k}.npy").exists()}
    fit_info = {k: json.loads((score_dir / f"{k}.json").read_text()) for k in raw}
    drre_name, drre_path = cfg["drre"]
    drre = np.load(drre_path).astype(np.float64)
    assert len(drre) == len(val)

    # Tái lập baseline
    repro = {"gbdt_28_vs_stored_max_abs_diff": None}
    if cfg["stored_gbdt"].exists() and "G_M0" in raw:
        stored = np.load(cfg["stored_gbdt"]).astype(np.float64)
        repro = {"gbdt_28_vs_stored_max_abs_diff": float(np.max(np.abs(stored - raw["G_M0"]))),
                 "auprc_full_val_reproduced": ap(y_all[universe], raw["G_M0"][universe]),
                 "auprc_full_val_stored_scores": ap(y_all[universe], stored[universe]),
                 "auprc_full_val_reported_round2": cfg["stored_auprc"], **fit_info["G_M0"]}

    # Chia val-chọn / val-báo-cáo (nửa theo thời gian trong vũ trụ chấm điểm)
    idx = np.flatnonzero(universe)
    idx = idx[np.argsort(val["timestamp"].to_numpy()[idx], kind="stable")]
    sel, rep = idx[: len(idx) // 2], idx[len(idx) // 2:]
    pct = {k: percentile(v, universe) for k, v in raw.items()}
    pct_drre = percentile(drre, universe)
    pattern = val["laundering_pattern"].astype(object).fillna("").astype(str).to_numpy()
    scope = attempt_table(args.dataset, val).to_numpy()

    rows, final_scores = [], {}
    for name, (gbdt, blend) in CONFIGS.items():
        if gbdt not in raw:
            continue
        w = 0.0
        if blend:
            grid = {w_: ap(y_all[sel], (1 - w_) * pct[gbdt][sel] + w_ * pct_drre[sel]) for w_ in W_GRID}
            w = max(grid, key=grid.get)
        system = (1 - w) * pct[gbdt] + w * pct_drre
        final_scores[name] = system
        th = threshold_rules(y_all[sel], system[sel])
        row = {"config": name, "variant": "strict" if name.endswith("s") else "standard",
               "description": DESCRIPTION[name.rstrip("s")], "gbdt": gbdt, "n_features": len(sets[gbdt]),
               "w_drre": w, "fit_seconds": fit_info[gbdt]["fit_seconds"],
               "predict_us_per_tx": fit_info[gbdt]["predict_us_per_tx"]}
        for part, ids in (("select", sel), ("report", rep)):
            for k, v in metrics(y_all[ids], system[ids]).items():
                row[f"{part}_{k}"] = v
        for level in ("critical", "medium"):
            for k, v in at_threshold(y_all[rep], system[rep], th[level]).items():
                row[f"report_{level}_{k}"] = v
        rows.append(row)
        log.info("%s: AUPRC chọn %.4f · báo cáo %.4f (w=%.3f)", name, row["select_auprc"], row["report_auprc"], w)
    bench = pd.DataFrame(rows)

    # Bootstrap ghép cặp trên val-báo-cáo
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(rep), len(rep)) for _ in range(args.bootstrap)]
    yr = y_all[rep]

    def ci(a: str, b: str) -> list[float]:
        sa, sb = final_scores[a][rep], final_scores[b][rep]
        diffs = [ap(yr[d], sa[d]) - ap(yr[d], sb[d]) for d in draws]
        return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    pairs = [(c, "M0") for c in ("M1", "M2", "M3", "M4")] + [(c, "M0s") for c in ("M1s", "M2s", "M3s", "M4s")] \
        + [("M0s", "M0")]
    deltas = {}
    for a, b in pairs:
        if a in final_scores and b in final_scores:
            d = float(bench.set_index("config").loc[a, "report_auprc"] - bench.set_index("config").loc[b, "report_auprc"])
            deltas[f"{a} vs {b}"] = {"delta_report_auprc": d, "ci95": ci(a, b)}
            log.info("Δ %s vs %s: %+.4f %s", a, b, d, deltas[f"{a} vs {b}"]["ci95"])

    # Ablation (mô hình GBDT, không trộn), cả hai biến thể
    abl = []
    for g, fs in sets.items():
        if g not in raw:
            continue
        s_ = pct[g]
        abl.append({"model": g, "n_features": len(fs), "select_auprc": ap(y_all[sel], s_[sel]),
                    "report_auprc": ap(y_all[rep], s_[rep]),
                    "report_caught@1000": int(y_all[rep][np.argsort(-s_[rep], kind="stable")[:1000]].sum())})
    abl.append({"model": f"DRRE {drre_name} riêng", "n_features": 28, "select_auprc": ap(y_all[sel], pct_drre[sel]),
                "report_auprc": ap(y_all[rep], pct_drre[rep]),
                "report_caught@1000": int(y_all[rep][np.argsort(-pct_drre[rep], kind="stable")[:1000]].sum())})
    ablation = pd.DataFrame(abl)

    # Theo kiểu hình & phạm vi vụ (val-báo-cáo, ngưỡng 🟡 chọn trên val-chọn và top-1000)
    typ = []
    for name, system in final_scores.items():
        th = threshold_rules(y_all[sel], system[sel])["medium"]
        flagged = system[rep] >= th
        top = np.zeros(len(rep), bool)
        top[np.argsort(-system[rep], kind="stable")[:1000]] = True
        for group, values in (("pattern", pattern[rep]), ("scope", scope[rep])):
            for g in sorted(set(values[yr])):
                mask = yr & (values == g)
                typ.append({"config": name, "group": group, "value": g or "UNSPECIFIED", "n_pos": int(mask.sum()),
                            "recall_at_medium": float(flagged[mask].mean()), "recall_at_top1000": float(top[mask].mean())})
    typology = pd.DataFrame(typ)

    best, chosen = select_model(bench)

    stem = args.dataset.lower().replace("-", "_")
    bench.to_csv(OUT / f"model_benchmark_{stem}.csv", index=False)
    ablation.to_csv(OUT / f"ablation_{stem}.csv", index=False)
    typology.to_csv(OUT / f"typology_{stem}.csv", index=False)
    (OUT / f"phase3_{stem}.json").write_text(json.dumps({
        "dataset": args.dataset, "baseline_reproduction": repro, "deltas_report": deltas,
        "val_select": {"rows": len(sel), "pos": int(y_all[sel].sum()),
                       "time": [str(val["timestamp"].iloc[sel[0]]), str(val["timestamp"].iloc[sel[-1]])]},
        "val_report": {"rows": len(rep), "pos": int(y_all[rep].sum()),
                       "time": [str(val["timestamp"].iloc[rep[0]]), str(val["timestamp"].iloc[rep[-1]])]},
        "scope_counts_report": pd.Series(scope[rep][yr]).value_counts().to_dict(),
        "selection": {"best_by_select_auprc": best, "chosen": chosen, "candidates": list(CANDIDATES),
                      "rule": "không rò rỉ đã biết (M0s, M1s, M2s); AUPRC val-chọn cao nhất; "
                              "ưu tiên bản đơn giản hơn nếu kém < 0,005"},
        "bootstrap_rounds": args.bootstrap}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info("Chọn: %s (tốt nhất theo val-chọn: %s)", chosen, best)


CANDIDATES = ("M0s", "M1s", "M2s")  # không rò rỉ đã biết — xem docstring


def select_model(bench: pd.DataFrame) -> tuple[str, str]:
    """Quy tắc đặt trước, CHỈ dùng AUPRC val-chọn."""
    cand = bench.set_index("config").loc[[c for c in CANDIDATES if c in bench["config"].values], "select_auprc"]
    best = cand.idxmax()
    for c in CANDIDATES:  # theo độ phức tạp tăng dần
        if c in cand.index and CANDIDATES.index(c) < CANDIDATES.index(best) and cand[best] - cand[c] < 0.005:
            return best, c
    return best, best


def cmd_select(args) -> None:
    """Áp lại quy tắc chọn trên model_benchmark_<bộ>.csv đã có (không tính lại điểm)."""
    stem = args.dataset.lower().replace("-", "_")
    bench = pd.read_csv(OUT / f"model_benchmark_{stem}.csv")
    best, chosen = select_model(bench)
    path = OUT / f"phase3_{stem}.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["selection_initial_implementation"] = info.get("selection_initial_implementation", info["selection"])
    info["selection"] = {"best_by_select_auprc": best, "chosen": chosen, "candidates": list(CANDIDATES),
                         "rule": "không rò rỉ đã biết (M0s, M1s, M2s); AUPRC val-chọn cao nhất; "
                                 "ưu tiên bản đơn giản hơn nếu kém < 0,005"}
    path.write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info("Chọn: %s (tốt nhất theo val-chọn: %s)", chosen, best)


# ---------------------------------------------------------------- SHAP
def cmd_shap(args) -> None:
    import joblib
    import shap

    stem = args.dataset.lower().replace("-", "_")
    info = json.loads((OUT / f"phase3_{stem}.json").read_text(encoding="utf-8"))
    gbdt = CONFIGS[args.config or info["selection"]["chosen"]][0]
    features = gbdt_sets()[gbdt]
    model = joblib.load(MODELS / args.dataset / f"{gbdt.replace('+', '_')}.joblib")
    processed = ROOT / "data" / DATASETS[args.dataset]["dir"]
    val = read_split(processed / "amlworld_val.parquet", features + ["label", "eval_universe", "timestamp"])
    val = val[val["eval_universe"].fillna(True).astype(bool)].sort_values("timestamp", kind="stable")
    rep = val.iloc[len(val) // 2:]
    y = rep["label"].astype(bool).to_numpy()
    rng = np.random.default_rng(SEED)
    pos_idx = np.flatnonzero(y)
    neg_idx = rng.choice(np.flatnonzero(~y), size=min(args.shap_neg, int((~y).sum())), replace=False)
    pick = np.sort(np.r_[rng.choice(pos_idx, size=min(args.shap_pos, len(pos_idx)), replace=False), neg_idx])
    x = rep.iloc[pick][features].to_numpy(np.float32)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    values = values[1] if isinstance(values, list) else values
    yp = y[pick]
    table = pd.DataFrame({
        "feature": features, "mean_abs_shap": np.abs(values).mean(0),
        "mean_shap_laundering": values[yp].mean(0), "mean_shap_normal": values[~yp].mean(0),
        "mean_abs_shap_laundering": np.abs(values[yp]).mean(0),
    }).sort_values("mean_abs_shap", ascending=False)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = model.decision_function(x) if hasattr(model, "decision_function") else None
    additivity = float(np.max(np.abs(base + values.sum(1) - margin))) if margin is not None else None
    table.to_csv(OUT / f"shap_global_{stem}_{gbdt.replace('+', '_')}.csv", index=False)
    (OUT / f"shap_meta_{stem}.json").write_text(json.dumps({
        "model": gbdt, "rows": len(pick), "laundering_rows": int(yp.sum()), "expected_value": base,
        "additivity_max_abs_error": additivity}, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("SHAP %s trên %d dòng (%d dương); sai số cộng tính %.2e", gbdt, len(pick), int(yp.sum()), additivity or -1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "eval", "select", "shap"])
    parser.add_argument("--dataset", default="HI-Medium", choices=sorted(DATASETS))
    parser.add_argument("--only", default="", help="fit: chỉ các mô hình GBDT này (phân tách bằng dấu phẩy)")
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--config", default="", help="shap: cấu hình (mặc định: cấu hình được chọn)")
    parser.add_argument("--shap-pos", type=int, default=3000)
    parser.add_argument("--shap-neg", type=int, default=20000)
    args = parser.parse_args()
    if sys.platform == "win32":  # giữ máy không ngủ trong lúc chạy dài
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    OUT.mkdir(parents=True, exist_ok=True)
    {"fit": cmd_fit, "eval": cmd_eval, "select": cmd_select, "shap": cmd_shap}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
