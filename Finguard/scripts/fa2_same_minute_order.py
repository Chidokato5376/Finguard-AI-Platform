"""FA 2.0 Phase 2 — đo độ phụ thuộc của 18 đặc trưng gốc vào thứ tự dòng TRONG CÙNG MỘT PHÚT.

AMLWorld ghi thời điểm tới phút; thứ tự các giao dịch cùng phút trong file không mang nghĩa.
Đặc trưng gốc (src/data/features.py, graph_features.py) tích lũy theo thứ tự dòng, nên dòng
cùng phút đứng trước được coi là "quá khứ". Script tính đặc trưng hai lần — thứ tự file gốc và
thứ tự cùng-phút bị ĐẢO NGƯỢC — rồi đếm dòng có giá trị khác nhau. Chỉ đọc, không ghi dữ liệu.

    python -X utf8 scripts/fa2_same_minute_order.py --raw ../../HI-Small_Trans.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.data.features import add_causal_features  # noqa: E402
from src.data.graph_features import add_graph_features  # noqa: E402
from src.data.loaders import load_amlworld  # noqa: E402
from src.data.preprocessing import normalize_amount  # noqa: E402

FEATURES = ["log_n_prior", "log_gap", "z_amount", "log_amount_ratio", "new_counterparty", "log_n_distinct_cp",
            "log_n_prior_as_cp", "log_n_distinct_senders", "log_amt_out_prior", "log_amt_in_prior",
            "log_n_in_prior", "passthrough_ratio", "flow_imbalance", "log_cp_amt_in_prior"]


def featurize(df):
    out = add_graph_features(add_causal_features(normalize_amount(df), "amlworld"), "amlworld")
    return out.sort_values("_row").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(ROOT.parents[1] / "HI-Small_Trans.csv"))
    args = parser.parse_args()
    df = load_amlworld(args.raw)
    df["_row"] = np.arange(len(df))
    a = featurize(df)
    b = featurize(df.iloc[::-1].reset_index(drop=True))  # sắp ổn định theo thời gian → cùng phút bị đảo
    label = a["label"].astype(bool).to_numpy()
    result = {"rows": len(a), "features": {}}
    any_diff = np.zeros(len(a), bool)
    for f in FEATURES:
        diff = ~np.isclose(a[f].to_numpy(float), b[f].to_numpy(float), rtol=1e-9, atol=1e-12)
        any_diff |= diff
        result["features"][f] = {"rows_changed": int(diff.sum()), "share": float(diff.mean()),
                                 "share_among_laundering": float(diff[label].mean())}
    result["rows_with_any_change"] = int(any_diff.sum())
    result["share_with_any_change"] = float(any_diff.mean())
    result["share_with_any_change_laundering"] = float(any_diff[label].mean())
    # Ảnh hưởng lên mô hình: GBDT cấu hình M0 trên 18 đặc trưng gốc, học trên train, đo trên val-chọn
    # (nửa đầu val theo thời gian). Split theo mốc thời gian của processed_aml_v2; bỏ kênh wire/reinvestment.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score

    base18 = FEATURES + ["amount_norm", "hour_cos", "dow", "channel_encoded"]
    bounds = ("2022-09-07 14:52", "2022-09-09 03:14")
    models = {}
    for name, frame in (("thu_tu_file", a), ("cung_phut_dao_nguoc", b)):
        frame = frame.copy()
        frame["channel_encoded"] = frame["channel"].astype("category").cat.codes
        ok = ~frame["channel"].isin(["wire", "reinvestment"])
        tr = frame[ok & (frame["timestamp"] < bounds[0])]
        va = frame[ok & (frame["timestamp"] >= bounds[0]) & (frame["timestamp"] < bounds[1])]
        va = va.sort_values(["timestamp", "_row"]).iloc[: len(va) // 2]
        model = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", early_stopping=False,
                                               random_state=42)
        model.fit(tr[base18].to_numpy(np.float32), tr["label"].astype(bool).to_numpy())
        s = model.predict_proba(va[base18].to_numpy(np.float32))[:, 1]
        y = va["label"].astype(bool).to_numpy()
        models[name] = {"auprc_val_select": float(average_precision_score(y, s)),
                        "caught@500": int(y[np.argsort(-s, kind="stable")[:500]].sum()), "val_pos": int(y.sum())}
    result["gbdt_base18"] = models
    out = ROOT / "reports" / "phase_02_feature_engineering" / "same_minute_order_hi_small.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
