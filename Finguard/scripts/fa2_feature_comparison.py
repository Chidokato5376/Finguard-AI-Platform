"""FA 2.0 Phase 2 — so sánh bộ 28 đặc trưng hiện tại, bộ mới (RFD) và bộ kết hợp.

CHỈ dùng train để học và NỬA ĐẦU val (theo thời gian, gọi là val-chọn) để đo. Nửa sau val
(val-báo-cáo) và toàn bộ test KHÔNG được đọc ở đây — để dành cho Phase 3 và Phase 8.

Phân tích: tỷ lệ thiếu / giá trị thay thế (−1), phân phối theo lớp, tương quan Spearman
(mẫu 300.000 dòng train), cặp dư thừa |ρ| ≥ 0,9, AUPRC đơn biến, và mức đóng góp sơ bộ bằng
GBDT cùng cấu hình M0 (HistGradientBoosting 200 vòng, class_weight=balanced, không dừng sớm,
seed 42) + tầm quan trọng hoán vị trên val-chọn.

    python -X utf8 scripts/fa2_feature_comparison.py --dataset HI-Small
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

from src.data.scenarios import REGISTRY, RFD_MODULES, features_of  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402

DATASETS = {"HI-Small": "processed_aml_v2", "HI-Medium": "processed_hi_medium"}
OUT = ROOT / "reports" / "phase_02_feature_engineering"
SEED = 42
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("fa2_compare")


def current_28() -> list[str]:
    import json as _json

    bundle = ROOT / "prototype" / "bundle" / "results.json"
    return list(_json.loads(bundle.read_text(encoding="utf-8"))["features"])


def ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def caught_at(y: np.ndarray, s: np.ndarray, k: int) -> int:
    return int(y[np.argsort(-s, kind="stable")[:k]].sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HI-Small", choices=sorted(DATASETS))
    parser.add_argument("--no-models", action="store_true", help="chỉ phân tích mô tả, không học GBDT")
    parser.add_argument("--perm-rows", type=int, default=400_000)
    parser.add_argument("--sets", default="snew,scomb,rfd,s28strict,scombstrict")
    parser.add_argument("--tag", default="", help="hậu tố tên file kết quả")
    parser.add_argument("--window-hours", type=float, default=None,
                        help="tính lại đặc trưng RFD trong bộ nhớ với cửa sổ này (không ghi kho)")
    args = parser.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    t0 = time.monotonic()
    base28 = current_28()
    new = features_of(list(RFD_MODULES))
    scen10 = [f for f in base28 if any(f in REGISTRY[m].FEATURES for m in ("mule_chain", "cross_bank_fx", "cycle"))]
    base18 = [f for f in base28 if f not in scen10]
    strict_map = {f.removeprefix("bs_"): f for f in REGISTRY["base_strict"].FEATURES}
    s28_strict = [strict_map.get(f, f) for f in base28]
    all_sets = {"s28": ("S28 (hiện tại)", base28), "snew": ("SNEW (18 gốc + RFD)", base18 + new),
                "scomb": ("SCOMB (28 + RFD)", base28 + new), "rfd": ("RFD riêng", new),
                "s28strict": ("S28-strict (14 gốc nghiêm ngặt)", s28_strict),
                "scombstrict": ("SCOMB-strict (S28-strict + RFD)", s28_strict + new)}
    chosen = ["s28"] + [k for k in args.sets.split(",") if k in all_sets and k != "s28"]
    sets = {all_sets[k][0]: all_sets[k][1] for k in chosen}
    new_all = list(dict.fromkeys(new + list(strict_map.values())))
    cols = list(dict.fromkeys(base28 + new_all)) + ["label", "eval_universe", "laundering_pattern", "timestamp"]
    processed = ROOT / "data" / DATASETS[args.dataset]
    if args.window_hours is None:
        train = read_split(processed / "amlworld_train.parquet", cols)
        val = read_split(processed / "amlworld_val.parquet", cols)
    else:
        from scripts.fa2_window_sensitivity import build_stream
        from src.data.scenarios.stream import HOUR

        other = [c for c in cols if c not in new]
        train = read_split(processed / "amlworld_train.parquet", other)
        val = read_split(processed / "amlworld_val.parquet", other)
        stream, sizes = build_stream(processed)
        n_tr, n_va = sizes["train"], sizes["val"]
        for name in RFD_MODULES:
            module = REGISTRY[name]
            module.WINDOW = int(args.window_hours * HOUR)
            if hasattr(module, "RECENT"):
                module.RECENT = min(module.RECENT, module.WINDOW)
            for feature, column in module.compute(stream).items():
                train[feature] = column[:n_tr]
                val[feature] = column[n_tr:n_tr + n_va]
        del stream
        log.info("Đặc trưng RFD tính lại trong bộ nhớ với W = %.0f giờ", args.window_hours)
    train = train[train["eval_universe"].fillna(True).astype(bool)].reset_index(drop=True)
    val = val[val["eval_universe"].fillna(True).astype(bool)].sort_values("timestamp", kind="stable")
    val = val.iloc[: len(val) // 2].reset_index(drop=True)  # val-chọn
    log.info("train %d dòng (%d dương), val-chọn %d dòng (%d dương)", len(train), int(train["label"].sum()),
             len(val), int(val["label"].sum()))
    y_tr = train["label"].astype(bool).to_numpy()
    y_va = val["label"].astype(bool).to_numpy()
    pattern = val["laundering_pattern"].astype(object).fillna("").astype(str).to_numpy()

    # ---- Mô tả từng đặc trưng mới: thiếu, giá trị thay thế, phân phối theo lớp, AUPRC đơn biến
    rows = []
    for f in new_all + base28:
        tr, va = train[f].to_numpy(np.float64), val[f].to_numpy(np.float64)
        score = ap(y_va, va)
        flipped = ap(y_va, -va)
        rows.append({
            "feature": f, "set": ("RFD" if f in new else "gốc-nghiêm-ngặt" if f.startswith("bs_")
                                  else ("28-kịch bản" if f in scen10 else "28-gốc")),
            "nan_rate_train": float(np.isnan(tr).mean()), "sentinel_minus1_rate_train": float((tr == -1).mean()),
            "zero_rate_train": float((tr == 0).mean()),
            "median_pos_val": float(np.nanmedian(va[y_va])), "median_neg_val": float(np.nanmedian(va[~y_va])),
            "p90_pos_val": float(np.nanpercentile(va[y_va], 90)), "p90_neg_val": float(np.nanpercentile(va[~y_va], 90)),
            "auprc_univariate_val": max(score, flipped), "direction": "+" if score >= flipped else "−",
        })
    describe = pd.DataFrame(rows)
    base_rate = float(y_va.mean())

    # ---- Tương quan Spearman trên mẫu train
    sample = train.sample(n=min(300_000, len(train)), random_state=SEED)
    ranks = sample[list(dict.fromkeys(base28 + new_all))].rank(method="average")
    corr = ranks.corr()
    redundant = []
    feats = list(corr.columns)
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            rho = corr.loc[a, b]
            if np.isfinite(rho) and abs(rho) >= 0.9 and (a in new_all or b in new_all):
                redundant.append({"a": a, "b": b, "spearman": round(float(rho), 4)})
    max_with_28 = {f: (corr.loc[f, base28].abs().idxmax(), float(corr.loc[f, base28].abs().max()))
                   for f in new_all}

    # ---- Mức đóng góp sơ bộ bằng GBDT cấu hình M0
    models, scores = {}, {}
    if not args.no_models:
        for name, fs in sets.items():
            started = time.monotonic()
            model = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", early_stopping=False,
                                                   random_state=SEED)
            model.fit(train[fs].to_numpy(np.float32), y_tr)
            fit_s = time.monotonic() - started
            started = time.monotonic()
            s = model.predict_proba(val[fs].to_numpy(np.float32))[:, 1]
            pred_s = time.monotonic() - started
            scores[name] = s
            top = np.argsort(-s, kind="stable")[:1000]
            typ = {}
            for kind in sorted(set(pattern[y_va])):
                mask = y_va & (pattern == kind)
                typ[kind or "UNSPECIFIED?"] = round(float(mask[top].sum() / max(mask.sum(), 1)), 3)
            models[name] = {"n_features": len(fs), "auprc": ap(y_va, s), "caught@100": caught_at(y_va, s, 100),
                            "caught@500": caught_at(y_va, s, 500), "caught@1000": caught_at(y_va, s, 1000),
                            "fit_seconds": round(fit_s, 1), "predict_seconds": round(pred_s, 2),
                            "recall@1000_by_typology": typ}
            log.info("%s: AUPRC %.4f, caught@500 %d (%.0f s)", name, models[name]["auprc"],
                     models[name]["caught@500"], fit_s)
            if name in ("SCOMB (28 + RFD)", "SCOMB-strict (S28-strict + RFD)"):
                key = "comb" if name.startswith("SCOMB (") else "comb_strict"
                rng = np.random.default_rng(SEED)
                idx = np.sort(np.r_[np.flatnonzero(y_va), rng.choice(np.flatnonzero(~y_va),
                                    size=min(args.perm_rows, int((~y_va).sum())), replace=False)])
                imp = permutation_importance(model, val.loc[idx, fs].to_numpy(np.float32), y_va[idx],
                                             scoring="average_precision", n_repeats=3, random_state=SEED, n_jobs=1)
                describe = describe.merge(pd.DataFrame({"feature": fs, f"perm_importance_{key}": imp.importances_mean,
                                                        f"perm_importance_{key}_std": imp.importances_std}),
                                          on="feature", how="left")
        # Δ AUPRC kèm KTC 95% bootstrap ghép cặp (200 vòng) so với S28, trên val-chọn.
        rng = np.random.default_rng(SEED)
        draws = [rng.integers(0, len(y_va), len(y_va)) for _ in range(200)]
        ref_name = "S28 (hiện tại)"
        for name in models:
            if name == ref_name:
                continue
            diffs = [ap(y_va[d], scores[name][d]) - ap(y_va[d], scores[ref_name][d]) for d in draws]
            models[name]["delta_auprc_vs_S28"] = models[name]["auprc"] - models[ref_name]["auprc"]
            models[name]["delta_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    stem = args.dataset.lower().replace("-", "_") + (f"_w{args.window_hours:.0f}h" if args.window_hours else "")
    stem += args.tag
    describe["max_abs_spearman_with_28"] = describe["feature"].map(lambda f: max_with_28.get(f, (None, np.nan))[1])
    describe["most_similar_in_28"] = describe["feature"].map(lambda f: max_with_28.get(f, (None, None))[0])
    describe.to_csv(OUT / f"feature_comparison_{stem}.csv", index=False)
    corr.loc[new_all, :].round(4).to_csv(OUT / f"spearman_rfd_vs_all_{stem}.csv")
    result = {"dataset": args.dataset, "rfd_window_hours": args.window_hours or "config", "train_rows": len(train), "train_pos": int(y_tr.sum()),
              "val_select_rows": len(val), "val_select_pos": int(y_va.sum()), "base_rate": base_rate,
              "val_select_time": [str(val["timestamp"].min()), str(val["timestamp"].max())],
              "sets": {k: v for k, v in sets.items()}, "models": models, "redundant_pairs": redundant,
              "seconds": round(time.monotonic() - t0, 1)}
    (OUT / f"feature_comparison_{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
    log.info("Xong trong %.0f s", time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
