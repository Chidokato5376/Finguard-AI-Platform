"""Dựng gói dữ liệu cho prototype web (prototype/bundle/).

Từ FA 2.0 Phase 8 (29/11/2026), mô hình của web là **GBDT M2s** (42 cột: 18 gốc strict + 10 kịch bản + 14 mạng
lưới FAN-IN / FAN-OUT / Intermediary) — mô hình được chọn ở Phase 3 và kiểm định trên tập test ở Phase 8.
Không học lại: dùng đúng mô hình seed 42 của Phase 3 (models/fa2_phase3/HI-Medium/G_M2s.joblib).
Điểm hệ thống = phân vị điểm M2s trên toàn val (DRRE R7 không còn trong điểm: học trên cột có rò rỉ thứ tự).

Gói gồm:
  data/hi_medium_val_window.parquet  3 giờ liên tục của val HI-Medium: 42 đặc trưng, nhãn, kiểu hình, điểm M2s,
                                     điểm cũ (gbdt_28 = M0, R7) chỉ để so sánh
  data/graph_context.parquet         giao dịch ±24 giờ quanh 300 cảnh báo điểm cao (vẽ đường đi của tiền)
  models/gbdt_m2s_hi_medium.joblib   GBDT M2s
  models/drre_r*.pt, gbdt_28_*.joblib  mô hình nghiên cứu / mô hình web cũ (tham khảo, tải về)
  reference.npz                      phân vị điểm trên toàn val, phân vị từng đặc trưng
  results.json                       ngưỡng (chọn trên val-chọn), hiệu chỉnh, kết quả test Phase 8, bảng xếp hạng...

Chỉ dùng train / val để dựng; kết quả test chỉ ĐỌC từ reports/phase_08_validation (đã chạy một lần).

    python -X utf8 scripts/build_prototype_bundle.py [--only-graph]
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.scenarios.store import read_split  # noqa: E402

MEDIUM = ROOT / "data/processed_hi_medium"
SCORES_M = ROOT / "reports/r7/leaderboard/processed_hi_medium_val/scores"          # điểm cũ M0 / R7
P3 = ROOT / "reports/phase_03_detection/scores/HI-Medium"
P8 = ROOT / "reports/phase_08_validation"
MODEL_SRC = ROOT / "models/fa2_phase3/HI-Medium/G_M2s.joblib"
MODEL_FILE = "gbdt_m2s_hi_medium.joblib"
OUT = ROOT / "prototype/bundle"
WINDOW = ("2022-09-13 09:00", "2022-09-13 12:00")  # 3 giờ liên tục trong val
W_DRRE = 0.0
N_QUANTILES = 100_001
CHECKPOINTS = {
    "R2": "drre_r2_hi_small.pt", "R3": "drre_r3_hi_small.pt", "R4": "drre_r4_hi_small.pt",
    "R5": "drre_r5_hi_small.pt", "R6": "drre_r6_hi_small.pt", "R6a": "drre_r6a_hi_small.pt",
    "R6b": "drre_r6b_hi_small.pt", "R7": "drre_r7_hi_medium.pt",
}
CURVE_LOGS = {
    "R2": "r2_hi_small", "R3": "r3_hi_small", "R4": "r4_hi_small", "R5": "r5_hi_small",
    "R6b": "r6b_hi_small", "R7": "r7_chain", "v1 HI-Medium (đợt 1, đồ thị nhìn trước)": "train_hi_medium",
}


def percentile_of(reference_sorted: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Tỷ lệ giao dịch val có điểm NHỎ HƠN HOẶC BẰNG giá trị (0..1)."""
    return np.searchsorted(reference_sorted, values, side="right") / len(reference_sorted)


def calibration(system_u: np.ndarray, y_u: np.ndarray, n_knots: int = 400) -> dict:
    """Xác suất rửa tiền ước tính theo điểm hệ thống (hồi quy đẳng trương trên val).
    Lưu dạng nút (x, y) để nội suy; nút dày ở đuôi trên, nơi có cảnh báo."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(system_u, y_u.astype(float))
    grid = np.unique(np.concatenate([np.linspace(0, 0.99, 100),
                                     1 - np.geomspace(1e-2, 1e-6, n_knots - 100)]))
    return {"x": grid.tolist(), "y": iso.predict(grid).tolist()}


def graph_context(val: pd.DataFrame, system: np.ndarray, sample: pd.DataFrame, n_alerts: int = 300,
                  hours: int = 24, per_alert: int = 150) -> pd.DataFrame:
    """Giao dịch quanh mỗi cảnh báo điểm cao của khung mẫu, lấy từ TOÀN BỘ val trong ±`hours` giờ:
    chạm người gửi/người nhận (bước 1) và chạm các tài khoản đó (bước 2); giữ `per_alert` giao dịch
    gần thời điểm cảnh báo nhất. Dùng để vẽ đường đi của tiền vượt ra ngoài khung 3 giờ."""
    cols = ["timestamp", "account_id", "counterparty_id", "amount", "currency", "label", "laundering_pattern"]
    frame = val[cols].copy()
    frame["score_he_thong"] = system.astype(np.float32)
    frame["laundering_pattern"] = frame["laundering_pattern"].astype(object).fillna("").astype(str)
    for c in ("account_id", "counterparty_id", "currency"):
        frame[c] = frame[c].astype(str)
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    ts = frame["timestamp"].to_numpy()
    top = sample.sort_values("score_he_thong", ascending=False).head(n_alerts)
    parts = []
    for r in top.itertuples():
        lo, hi = np.searchsorted(ts, [np.datetime64(r.timestamp - pd.Timedelta(hours=hours)),
                                      np.datetime64(r.timestamp + pd.Timedelta(hours=hours))])
        near = frame.iloc[lo:hi]
        accounts = {r.account_id, r.counterparty_id}
        for _ in range(2):
            hit = near[near["account_id"].isin(accounts) | near["counterparty_id"].isin(accounts)]
            accounts = set(hit["account_id"]) | set(hit["counterparty_id"])
        gap = (hit["timestamp"] - r.timestamp).abs()
        keep = hit.loc[gap.sort_values(kind="stable").index[:per_alert]].copy()
        keep["alert_tx"] = int(r.tx_id)
        keep["is_alert"] = ((keep["account_id"] == r.account_id) & (keep["counterparty_id"] == r.counterparty_id)
                            & (keep["timestamp"] == r.timestamp))
        parts.append(keep)
    return pd.concat(parts, ignore_index=True)


def curve_from_log(name: str) -> list[float]:
    text = (ROOT / "logs" / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    epochs: dict[int, float] = {}
    for k, v in re.findall(r"Epoch (\d+) \| Val AUPRC = ([0-9.]+)", text):
        epochs[int(k)] = float(v)  # lần chạy sau cùng của mỗi epoch thắng
    return [epochs[k] for k in sorted(epochs)]


def _ap(y, s) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def test_results() -> dict:
    """Kết quả tập test Phase 8 (đã chạy MỘT lần) — chỉ đọc để hiển thị."""
    if not (P8 / "test_runs.csv").exists():
        return {}
    runs = pd.read_csv(P8 / "test_runs.csv")
    res = json.loads((P8 / "test_results.json").read_text(encoding="utf-8"))
    out = {"ran_at": res["started_at"], "rows": res["test_rows_universe"], "positives": res["test_pos"],
           "deltas_seed42": res["deltas_seed42"], "primary_auprc_seed42_ci95": res["primary_auprc_seed42_ci95"],
           "models": {}}
    keys = ("auprc", "critical_precision", "critical_recall", "critical_f1", "critical_alert_share",
            "medium_precision", "medium_recall", "medium_alert_share", "predict_us_per_tx")
    for m, g in runs.groupby("model"):
        s42 = g[g.seed == 42].iloc[0]
        out["models"][m] = {"auprc_mean": float(g.auprc.mean()), "auprc_std": float(g.auprc.std()),
                            "roc_auc_mean": float(g.roc_auc.mean()),
                            "precision@1000_mean": float(g["precision@1000"].mean()),
                            "critical_f1_mean": float(g.critical_f1.mean()),
                            "seed42": {k: float(s42[k]) for k in keys}}
    cl = pd.read_csv(P8 / "test_case_level.csv")
    out["case_recall"] = {m: dict(zip(g["group"], g["case_recall_medium"].astype(float)))
                          for m, g in cl[cl.by.isin(["all", "scope"])].groupby("model")}
    return out


def main() -> int:
    t0 = time.monotonic()
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(parents=True, exist_ok=True)

    features = json.loads((P3 / "G_M2s.json").read_text())["features"]
    base_cols = ["account_id", "counterparty_id", "timestamp", "amount", "currency", "channel",
                 "label", "laundering_pattern", "eval_universe"]
    val = read_split(MEDIUM / "amlworld_val.parquet", features + base_cols)
    m2s = np.load(P3 / "G_M2s.npy").astype(np.float64)
    old = {n: np.load(SCORES_M / f"{n}.npy") for n in ("gbdt_28", "R7")}
    assert len(m2s) == len(val) and all(len(s) == len(val) for s in old.values())
    universe = val["eval_universe"].fillna(True).to_numpy(bool)

    # Thang chung: phân vị trên toàn val (vũ trụ chấm điểm). Điểm hệ thống = phân vị M2s.
    ref_g = np.sort(m2s[universe])
    system = percentile_of(ref_g, m2s)
    pct_old = {n: percentile_of(np.sort(s[universe]), s) for n, s in old.items()}
    y_all = val["label"].fillna(False).astype(bool).to_numpy()
    y_u, sys_u = y_all[universe], system[universe]

    # Ngưỡng chọn trên VAL-CHỌN (nửa đầu val theo thời gian) như Phase 3 / 8; báo cáo trên val-báo-cáo.
    idx = np.flatnonzero(universe)
    idx = idx[np.argsort(val["timestamp"].to_numpy()[idx], kind="stable")]
    sel, rep = idx[: len(idx) // 2], idx[len(idx) // 2:]
    ys, ss = y_all[sel], system[sel]
    order = np.argsort(-ss, kind="stable")
    tp = np.cumsum(ys[order])
    k = np.arange(1, len(order) + 1)
    k_crit = int(np.argmax(2 * tp / (k + ys.sum()))) + 1
    k_med = int(np.searchsorted(tp, 0.70 * ys.sum())) + 1
    th_c, th_m = float(ss[order[k_crit - 1]]), float(ss[order[k_med - 1]])

    def at(th, ids):
        f = system[ids] >= th
        t = int((f & y_all[ids]).sum())
        return t / max(f.sum(), 1), t / max(y_all[ids].sum(), 1), float(f.mean())

    (pc, rc, shc), (pm, rm, shm) = at(th_c, rep), at(th_m, rep)
    thresholds = {
        "critical": th_c, "medium": th_m, "critical_top_share": shc, "medium_top_share": shm,
        "critical_precision": pc, "critical_recall": rc, "medium_precision": pm, "medium_recall": rm,
        "chosen_on": "val-chọn (nửa đầu val theo thời gian)", "reported_on": "val-báo-cáo (nửa sau val)",
    }
    print("Ngưỡng:", json.dumps(thresholds, indent=1, ensure_ascii=False))

    # Khung giờ mẫu (thứ tự thời gian), kèm điểm đã chấm với đủ lịch sử.
    ts = val["timestamp"]
    keep = ((ts >= WINDOW[0]) & (ts < WINDOW[1])).to_numpy()
    sample = val.loc[keep].copy()
    sample["score_gbdt"] = m2s[keep].astype(np.float32)
    sample["pct_gbdt"] = system[keep].astype(np.float32)
    for n in old:
        sample[f"score_{n}"] = old[n][keep].astype(np.float32)
        sample[f"pct_{n}"] = pct_old[n][keep].astype(np.float32)
    sample["score_he_thong"] = system[keep].astype(np.float32)
    sample = sample.sort_values("timestamp", kind="stable").reset_index(drop=True)
    for c in ("account_id", "counterparty_id", "currency", "channel"):
        sample[c] = sample[c].astype(str)
    sample["laundering_pattern"] = sample["laundering_pattern"].astype(object).fillna("").astype(str)
    sample.to_parquet(OUT / "data/hi_medium_val_window.parquet", index=False, compression="zstd")
    print(f"Mẫu: {len(sample):,} dòng, {int(sample['label'].sum())} vụ, {sample['account_id'].nunique():,} tài khoản gửi")
    context = graph_context(val, system, sample.assign(tx_id=np.arange(len(sample))))
    context.to_parquet(OUT / "data/graph_context.parquet", index=False, compression="zstd")
    print(f"Ngữ cảnh đồ thị: {len(context):,} giao dịch quanh {context['alert_tx'].nunique()} cảnh báo")
    if "--only-graph" in sys.argv:
        return 0

    # Mô hình: KHÔNG học lại — chép mô hình Phase 3 và kiểm tra trùng điểm đã lưu.
    model = joblib.load(MODEL_SRC)
    again = model.predict_proba(sample[features].to_numpy(np.float32))[:, 1]
    gap = float(np.max(np.abs(again - sample["score_gbdt"].to_numpy(np.float64))))
    print(f"M2s chấm lại khung mẫu so với điểm Phase 3: lệch lớn nhất {gap:.2e}")
    assert gap < 1e-5
    shutil.copy2(MODEL_SRC, OUT / "models" / MODEL_FILE)

    from sklearn.inspection import permutation_importance

    su = sample["eval_universe"].fillna(True).to_numpy(bool)
    imp = permutation_importance(model, sample.loc[su, features].to_numpy(np.float32),
                                 sample.loc[su, "label"].astype(bool).to_numpy(),
                                 scoring="average_precision", n_repeats=3, random_state=42, n_jobs=1)
    importance = dict(zip(features, imp.importances_mean.astype(float).tolist()))

    feat_q = np.stack([np.nanpercentile(val.loc[universe, f].to_numpy(np.float64), np.arange(101))
                       for f in features]).astype(np.float32)
    grid = np.linspace(0, 1, N_QUANTILES)
    np.savez_compressed(
        OUT / "reference.npz", gbdt=np.quantile(ref_g, grid).astype(np.float64),
        gbdt_28=np.quantile(np.sort(old["gbdt_28"][universe]), grid).astype(np.float64),
        R7=np.quantile(np.sort(old["R7"][universe]), grid).astype(np.float64),
        he_thong=np.quantile(np.sort(sys_u), grid).astype(np.float64), features=np.array(features),
        feature_quantiles=feat_q)

    for file in CHECKPOINTS.values():
        if not (OUT / "models" / file).exists():
            shutil.copy2(ROOT / "models" / file, OUT / "models" / file)

    def board(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    results = {
        "model": {"name": "GBDT M2s", "file": MODEL_FILE, "n_features": len(features),
                  "description": "HistGradientBoosting 200 vòng, class_weight=balanced, seed 42 — 18 cột gốc strict + "
                                 "10 kịch bản + 14 mạng lưới (FAN-IN, FAN-OUT, Intermediary). Chọn ở Phase 3, kiểm "
                                 "định trên tập test ở Phase 8.",
                  "previous": "GBDT 28 (M0) + 5% DRRE R7 — thay ngày 29/11/2026 vì M0 dựa một phần vào thứ tự dòng "
                              "cùng phút của bộ sinh dữ liệu."},
        "window": WINDOW, "w_drre": W_DRRE, "thresholds": thresholds, "features": features,
        "calibration": calibration(sys_u, y_u), "importance": importance,
        "val_report_auprc": {"M2s": _ap(y_all[rep], m2s[rep]), "M0 (gbdt_28)": _ap(y_all[rep], old["gbdt_28"][rep])},
        "test_eval": test_results(),
        "leaderboard_hi_small": board(ROOT / "reports/leaderboard/processed_aml_v2_val/leaderboard.json"),
        "leaderboard_hi_medium": board(ROOT / "reports/r7/leaderboard/processed_hi_medium_val/leaderboard.json"),
        "p2_hi_small": board(ROOT / "reports/gate1/p2_stacking_R5.json"),
        "p2_hi_medium": board(ROOT / "reports/r7/leaderboard/processed_hi_medium_val/p2_stacking_R7.json"),
        "curves": {name: curve_from_log(log) for name, log in CURVE_LOGS.items()},
        "checkpoints": dict(CHECKPOINTS),
    }
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"Xong trong {time.monotonic() - t0:.0f} s — gói {total / 1e6:.1f} MB ở {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
