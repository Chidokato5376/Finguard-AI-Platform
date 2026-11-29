"""FA 2.0 Phase 8 — kiểm định mô hình: nhiều seed trên train/val, và đánh giá tập test MỘT LẦN.

Giao thức (đặt trước, có kiểm SHA-256): reports/phase_08_validation/test_protocol.md.

    python -X utf8 scripts/phase8_validation.py seeds --seeds 1,2,3,4      # học thêm 4 seed, chấm val
    python -X utf8 scripts/phase8_validation.py seed_report                 # mean / std / min / max trên val
    python -X utf8 scripts/phase8_validation.py test --confirm TOI-DONG-Y-CHAY-TEST-MOT-LAN   # CHỈ khi được đồng ý

Seed 42 dùng lại mô hình / điểm của Phase 3 (cùng cấu hình). Không chọn seed: mọi seed đều được báo cáo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import phase3_benchmark as P3  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402

DATASET = "HI-Medium"
PROCESSED = ROOT / "data" / "processed_hi_medium"
OUT = ROOT / "reports" / "phase_08_validation"
SCORES = OUT / "scores"
MODELS = ROOT / "models" / "fa2_phase8" / DATASET
PROTOCOL = OUT / "test_protocol.md"
LOCK = OUT / "TEST_RUN.lock"
CONFIRM = "TOI-DONG-Y-CHAY-TEST-MOT-LAN"
SEEDS = (42, 1, 2, 3, 4)
CONFIGS = {   # mô hình GBDT → mô tả (thứ tự = ablation của đặc tả Phase 8)
    "G_base18s": "GBDT only (18 cột gốc strict)",
    "G_M0s": "GBDT + đặc trưng mới (kịch bản, 28 cột)",
    "G_M0s+RT": "+ Rapid Transfer (34 cột)",
    "G_M2s": "+ Graph: FAN-IN / FAN-OUT / Intermediary (42 cột) — mô hình chính",
    "G_M4s": "Full RFD (48 cột)",
    "G_M0": "Mô hình web hiện tại (28 cột, có rò rỉ thứ tự)",
}
PRIMARY, KS, BOOT = "G_M2s", (100, 500, 1000, 2000), 200
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("phase8")


def sets() -> dict[str, list[str]]:
    s = P3.gbdt_sets()
    return {k: s[k] for k in CONFIGS}


def val_scores(seed: int, name: str) -> np.ndarray:
    p = (P3.OUT / "scores" / DATASET / f"{name}.npy") if seed == 42 else SCORES / "val" / f"seed{seed}" / f"{name}.npy"
    return np.load(p).astype(np.float64)


def model_path(seed: int, name: str) -> Path:
    fn = f"{name.replace('+', '_')}.joblib"
    return (P3.MODELS / DATASET / fn) if seed == 42 else MODELS / f"seed{seed}" / fn


# ---------------------------------------------------------------- 1. nhiều seed (train → val)
def cmd_seeds(args) -> None:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    S = sets()
    seeds = [int(s) for s in args.seeds.split(",")]
    todo = [(s, n) for s in seeds for n in S if not (SCORES / "val" / f"seed{s}" / f"{n}.npy").exists()]
    if not todo:
        log.info("Đủ điểm val cho mọi seed.")
        return
    columns = list(dict.fromkeys(c for v in S.values() for c in v))
    train = read_split(PROCESSED / "amlworld_train.parquet", columns + ["label", "eval_universe"])
    val = read_split(PROCESSED / "amlworld_val.parquet", columns)
    keep = train["eval_universe"].fillna(True).astype(bool).to_numpy()
    y = train.loc[keep, "label"].astype(bool).to_numpy()
    log.info("train %d dòng (%d dương); %d lượt học", int(keep.sum()), int(y.sum()), len(todo))
    for seed, name in todo:
        feats = S[name]
        t0 = time.monotonic()
        m = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", early_stopping=False, random_state=seed)
        m.fit(train.loc[keep, feats].to_numpy(np.float32), y)
        fit_s = time.monotonic() - t0
        t0 = time.monotonic()
        s = m.predict_proba(val[feats].to_numpy(np.float32))[:, 1].astype(np.float32)
        pred_s = time.monotonic() - t0
        d = SCORES / "val" / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        model_path(seed, name).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(m, model_path(seed, name), compress=3)
        np.save(d / f"{name}.npy", s)
        (d / f"{name}.json").write_text(json.dumps({"features": feats, "seed": seed, "fit_seconds": round(fit_s, 1),
                                                    "predict_us_per_tx": round(1e6 * pred_s / len(val), 3)}))
        log.info("seed %d %-10s học %.0f s, chấm %.1f s", seed, name, fit_s, pred_s)


def split_val():
    val = read_split(PROCESSED / "amlworld_val.parquet", ["label", "eval_universe", "timestamp"])
    uni = val["eval_universe"].fillna(True).astype(bool).to_numpy()
    idx = np.flatnonzero(uni)
    idx = idx[np.argsort(val["timestamp"].to_numpy()[idx], kind="stable")]
    return val["label"].astype(bool).to_numpy(), idx[: len(idx) // 2], idx[len(idx) // 2:]


def thresholds(y, s) -> dict:
    """🔴 = F1 tốt nhất, 🟡 = recall 70% (trên val-chọn) — giá trị điểm thô + tỷ lệ cảnh báo tương ứng."""
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(s) + 1)
    kc = int(np.argmax(2 * tp / (k + y.sum()))) + 1
    km = int(np.searchsorted(tp, 0.70 * y.sum())) + 1
    return {"critical": float(s[order[kc - 1]]), "medium": float(s[order[km - 1]]),
            "critical_share": kc / len(s), "medium_share": km / len(s)}


def cmd_seed_report(args) -> None:
    y, sel, rep = split_val()
    rows = []
    drre = P3.percentile(np.load(P3.DATASETS[DATASET]["drre"][1]).astype(np.float64), np.isin(np.arange(len(y)), np.r_[sel, rep]))
    uni = np.zeros(len(y), bool)
    uni[np.r_[sel, rep]] = True
    for seed in SEEDS:
        for name in CONFIGS:
            try:
                s = val_scores(seed, name)
            except FileNotFoundError:
                continue
            th = thresholds(y[sel], s[sel])
            row = {"seed": seed, "model": name, **{f"report_{k}": v for k, v in P3.metrics(y[rep], s[rep]).items()},
                   "select_auprc": P3.ap(y[sel], s[sel])}
            for lv in ("critical", "medium"):
                for k, v in P3.at_threshold(y[rep], s[rep], th[lv]).items():
                    row[f"report_{lv}_{k}"] = v
            rows.append(row)
            if name == "G_M0s":   # GBDT + DRRE (DRRE R7 một lần huấn luyện; trọng số chọn trên val-chọn)
                pct = P3.percentile(s, uni)
                grid = {w: P3.ap(y[sel], (1 - w) * pct[sel] + w * drre[sel]) for w in P3.W_GRID}
                w = max(grid, key=grid.get)
                b = (1 - w) * pct + w * drre
                rows.append({"seed": seed, "model": "G_M0s ⊕ DRRE R7", "w_drre": w, "select_auprc": grid[w],
                             **{f"report_{k}": v for k, v in P3.metrics(y[rep], b[rep]).items()}})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "multi_seed_val_runs.csv", index=False, encoding="utf-8-sig")
    cols = ["report_auprc", "report_roc_auc", "report_precision@1000", "report_recall@1000", "report_critical_f1",
            "report_critical_precision", "report_critical_recall", "report_medium_recall", "report_medium_precision"]
    agg = df.groupby("model", sort=False)[[c for c in cols if c in df]].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_seeds", df.groupby("model", sort=False)["seed"].nunique())
    agg.round(4).to_csv(OUT / "multi_seed_val_summary.csv", encoding="utf-8-sig")
    print(agg[["n_seeds", "report_auprc_mean", "report_auprc_std", "report_auprc_min", "report_auprc_max"]].round(4).to_string())


# ---------------------------------------------------------------- 2. tập test — MỘT LẦN
def pattern_table(frame: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """Mỗi dòng dương → pattern_id, kích thước vụ, phạm vi (trọn trong test / trải nhiều split / UNSPECIFIED)."""
    from src.data.loaders import parse_amlworld_patterns

    pats = parse_amlworld_patterns(ROOT.parents[1] / "HI-Medium_Patterns.txt")
    span = pats.groupby("pattern_id")["timestamp"].agg(["min", "max", "size"])
    inside = (span["min"] >= lo) & (span["max"] <= hi)
    pats = pats.assign(scope=pats["pattern_id"].map(inside).map({True: "trọn trong test", False: "trải nhiều split"}),
                       size=pats["pattern_id"].map(span["size"]))
    keys = ["account_id", "counterparty_id", "timestamp", "amount"]
    pos = frame.loc[frame["label"].astype(bool), keys].copy()
    pos["account_id"] = pos["account_id"].astype(str)
    pos["counterparty_id"] = pos["counterparty_id"].astype(str)
    pos["_row"] = pos.index
    m = pos.merge(pats[keys + ["pattern_id", "scope", "size", "laundering_pattern"]].drop_duplicates(keys), on=keys, how="left")
    m["scope"] = m["scope"].fillna("UNSPECIFIED")
    return m


def cmd_test(args) -> None:
    import joblib

    if args.confirm != CONFIRM:
        sys.exit(f"Từ chối: cần --confirm {CONFIRM} (chỉ khi chủ dự án đồng ý trong chat).")
    if LOCK.exists():
        sys.exit(f"Từ chối: tập test đã được chạy ({LOCK.read_text(encoding='utf-8')[:200]}). Giao thức chỉ cho chạy một lần.")
    proto_sha = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    frozen = (OUT / "test_protocol.sha256").read_text().strip() if (OUT / "test_protocol.sha256").exists() else None
    if frozen != proto_sha:
        sys.exit("Từ chối: giao thức đã bị sửa sau khi chốt (SHA-256 không khớp test_protocol.sha256).")
    S = sets()
    missing = [(s, n) for s in SEEDS for n in S if not model_path(s, n).exists()]
    if missing:
        sys.exit(f"Thiếu mô hình: {missing[:4]} — chạy lệnh seeds trước.")

    started_at = datetime.now().isoformat(timespec="seconds")
    y_val, sel, _ = split_val()
    columns = list(dict.fromkeys(c for v in S.values() for c in v))
    test = read_split(PROCESSED / "amlworld_test.parquet",
                      columns + ["label", "eval_universe", "laundering_pattern", "timestamp", "account_id",
                                 "counterparty_id", "amount"])
    uni = test["eval_universe"].fillna(True).astype(bool).to_numpy()
    T = test.loc[uni].reset_index(drop=True)
    y = T["label"].astype(bool).to_numpy()
    log.info("test: %d dòng trong vũ trụ chấm điểm, %d dương", len(T), int(y.sum()))

    scores, runs = {}, []
    for seed in SEEDS:
        for name, feats in S.items():
            m = joblib.load(model_path(seed, name))
            x = T[feats].to_numpy(np.float32)
            t0 = time.perf_counter()
            s = m.predict_proba(x)[:, 1].astype(np.float64)
            us = 1e6 * (time.perf_counter() - t0) / len(T)
            scores[(seed, name)] = s
            th = thresholds(y_val[sel], val_scores(seed, name)[sel])
            row = {"seed": seed, "model": name, "predict_us_per_tx": round(us, 3), **P3.metrics(y, s),
                   "th_critical": th["critical"], "th_medium": th["medium"]}
            for lv in ("critical", "medium"):
                for k, v in P3.at_threshold(y, s, th[lv]).items():
                    row[f"{lv}_{k}"] = v
                k_share = max(int(round(th[f"{lv}_share"] * len(s))), 1)   # thứ yếu: cùng tỷ lệ cảnh báo như val-chọn
                hit = int(y[np.argsort(-s, kind="stable")[:k_share]].sum())
                row[f"{lv}_sameshare_precision"], row[f"{lv}_sameshare_recall"] = hit / k_share, hit / max(y.sum(), 1)
            runs.append(row)
            log.info("seed %d %-10s AUPRC %.4f  F1🔴 %.3f  R🟡 %.3f", seed, name, row["auprc"], row["critical_f1"],
                     row["medium_recall"])
    runs = pd.DataFrame(runs)

    # khoảng tin cậy bootstrap ghép cặp (seed 42)
    rng = np.random.default_rng(42)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(BOOT)]
    deltas = {}
    for other in ("G_M0s", "G_M0", "G_base18s"):
        a, b = scores[(42, PRIMARY)], scores[(42, other)]
        d = [P3.ap(y[i], a[i]) - P3.ap(y[i], b[i]) for i in draws]
        deltas[f"{PRIMARY} − {other}"] = {"delta": P3.ap(y, a) - P3.ap(y, b),
                                          "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    ci_primary = [P3.ap(y[i], scores[(42, PRIMARY)][i]) for i in draws]

    # theo kiểu hình & theo vụ (seed 42, ngưỡng 🟡 & 🔴 của từng mô hình)
    pt = pattern_table(T, T["timestamp"].min(), T["timestamp"].max())
    pat = T["laundering_pattern"].astype(object).fillna("").astype(str).to_numpy()
    typ, cases = [], []
    for name in S:
        s = scores[(42, name)]
        r = runs[(runs.seed == 42) & (runs.model == name)].iloc[0]
        flag_m, flag_c = s >= r["th_medium"], s >= r["th_critical"]
        for g in sorted(set(pat[y])):
            mk = y & (pat == g)
            typ.append({"model": name, "pattern": g or "UNSPECIFIED", "n_pos": int(mk.sum()),
                        "recall_medium": float(flag_m[mk].mean()), "recall_critical": float(flag_c[mk].mean())})
        p = pt.assign(hit=flag_m[pt["_row"].to_numpy()])
        known = p[p["pattern_id"].notna()]
        per = known.groupby("pattern_id").agg(hit=("hit", "any"), size=("size", "first"), scope=("scope", "first"),
                                              ptype=("laundering_pattern", "first"))
        per["size_bin"] = pd.cut(per["size"], [0, 3, 6, 10, 20, 10_000], labels=["≤3", "4–6", "7–10", "11–20", ">20"])
        for col in ("scope", "size_bin", "ptype"):
            for g, d in per.groupby(col, observed=True):
                cases.append({"model": name, "by": col, "group": str(g), "n_cases": len(d),
                              "case_recall_medium": float(d["hit"].mean())})
        cases.append({"model": name, "by": "all", "group": "mọi vụ có nhãn kiểu hình", "n_cases": len(per),
                      "case_recall_medium": float(per["hit"].mean())})
        un = p[p["scope"] == "UNSPECIFIED"]
        cases.append({"model": name, "by": "scope", "group": "UNSPECIFIED (giao dịch)", "n_cases": len(un),
                      "case_recall_medium": float(un["hit"].mean()) if len(un) else float("nan")})

    agg = runs.groupby("model", sort=False)[["auprc", "roc_auc", "precision@1000", "recall@1000", "critical_f1",
                                            "critical_precision", "critical_recall", "medium_precision",
                                            "medium_recall", "predict_us_per_tx"]].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    runs.to_csv(OUT / "test_runs.csv", index=False, encoding="utf-8-sig")
    agg.round(5).to_csv(OUT / "test_summary_5seeds.csv", encoding="utf-8-sig")
    pd.DataFrame(typ).to_csv(OUT / "test_typology.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cases).to_csv(OUT / "test_case_level.csv", index=False, encoding="utf-8-sig")
    result = {"started_at": started_at, "finished_at": datetime.now().isoformat(timespec="seconds"),
              "protocol_sha256": proto_sha, "test_rows_universe": len(T), "test_pos": int(y.sum()),
              "test_time": [str(T["timestamp"].min()), str(T["timestamp"].max())],
              "primary": PRIMARY, "primary_auprc_seed42_ci95": [float(np.percentile(ci_primary, 2.5)),
                                                                 float(np.percentile(ci_primary, 97.5))],
              "deltas_seed42": deltas, "bootstrap_rounds": BOOT}
    (OUT / "test_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    res_sha = hashlib.sha256((OUT / "test_results.json").read_bytes()).hexdigest()
    LOCK.write_text(json.dumps({"ran_at": started_at, "protocol_sha256": proto_sha, "results_sha256": res_sha},
                               ensure_ascii=False), encoding="utf-8")
    print(agg[["auprc_mean", "auprc_std", "auprc_min", "auprc_max", "critical_f1_mean", "medium_recall_mean"]].round(4))
    print(json.dumps(deltas, ensure_ascii=False, indent=1))


def cmd_freeze(args) -> None:
    """Chốt giao thức: ghi SHA-256 của test_protocol.md (commit cùng lúc)."""
    sha = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    (OUT / "test_protocol.sha256").write_text(sha + "\n")
    print(sha)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["seeds", "seed_report", "freeze", "test"])
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--confirm", default="")
    args = ap.parse_args()
    {"seeds": cmd_seeds, "seed_report": cmd_seed_report, "freeze": cmd_freeze, "test": cmd_test}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
