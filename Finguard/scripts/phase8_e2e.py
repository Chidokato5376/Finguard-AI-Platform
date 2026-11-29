"""FA 2.0 Phase 8, Task 4 — kiểm thử ĐẦU-CUỐI trên dữ liệu MÔ PHỎNG (kịch bản A và B bơm vào giao dịch nền).

Giao dịch thô (CSV định dạng IBM AMLWorld) → kiểm tra dữ liệu → đặc trưng (đúng các mô-đun của train) → GBDT M2s
(mô hình Phase 3, không học lại) → engine mạng lưới (Phase 4) → cảnh báo → hồ sơ → phân công → điều tra → rà soát
→ phê duyệt → bản nháp STR → xuất DOCX / PDF / ZIP → nộp mô phỏng → đóng hồ sơ.

    python -X utf8 scripts/phase8_e2e.py          # ghi reports/phase_08_validation/e2e_run.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MODEL = ROOT / "models" / "fa2_phase3" / "HI-Medium" / "G_M2s.joblib"
VAL_SCORES = ROOT / "reports" / "phase_03_detection" / "scores" / "HI-Medium" / "G_M2s.npy"
MAPPINGS = ROOT / "data" / "processed_hi_medium" / "amlworld_categorical_mappings.json"
MODULES = ["base_strict", "mule_chain", "cross_bank_fx", "cycle", "rfd_fan_in", "rfd_fan_out", "rfd_intermediary"]
CHANNEL_MAP = {"ach": 0, "bitcoin": 1, "cash": 2, "cheque": 3, "credit card": 4, "reinvestment": 5, "wire": 6}


def medium_threshold() -> tuple[float, float]:
    """Ngưỡng 🟡 / 🔴 của M2s chọn trên val-chọn (Phase 3) — không chỉnh trên dữ liệu mô phỏng."""
    from scripts.phase8_validation import split_val, thresholds  # noqa: PLC0415

    y, sel, _ = split_val()
    th = thresholds(y[sel], np.load(VAL_SCORES).astype(np.float64)[sel])
    return th["medium"], th["critical"]


def build_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    from src.data.features import _hour_and_dow
    from src.data.preprocessing import apply_categorical_mapping, normalize_amount
    from src.data.scenarios import REGISTRY
    from src.data.scenarios.stream import Stream

    out = normalize_amount(df)
    mapping = json.loads(MAPPINGS.read_text())["channel"] if MAPPINGS.exists() else CHANNEL_MAP
    out = apply_categorical_mapping(out, {"channel": mapping})
    hour, dow = _hour_and_dow(out, "amlworld")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow"] = dow / 6.0
    out["amount_usd"] = out["amount"].astype(float)        # dữ liệu mô phỏng toàn USD
    stream = Stream.from_frame(out)
    for name in MODULES:
        for k, v in REGISTRY[name].compute(stream).items():
            out[k] = v
    missing = [f for f in features if f not in out]
    if missing:
        raise RuntimeError(f"Thiếu đặc trưng: {missing}")
    return out


def run_e2e(workdir: Path, seed: int = 7, with_pdf: bool = True) -> dict:
    import joblib

    from src.cases import CaseService
    from src.data.loaders import load_amlworld
    from src.data.validation import validate_raw_csv
    from src.network import detect
    from src.network.graph import TemporalGraph, load_config
    from src.reporting import STRService
    from src.reporting import export as X
    from src.simulation import patterns as SP

    steps, T = {}, {}

    def step(name, fn):
        t0 = time.perf_counter()
        res = fn()
        T[name] = round(time.perf_counter() - t0, 3)
        steps[name] = res
        return res

    # 1. tiếp nhận giao dịch (CSV định dạng IBM) — dữ liệu MÔ PHỎNG
    sim = SP.combine(SP.background(seed=seed), SP.fan_in_fan_out(seed=seed + 1), SP.layered_chain(seed=seed + 2))
    csv = workdir / "sim_transactions.csv"
    SP.to_amlworld_csv(sim, csv)
    df = step("1_ingestion", lambda: load_amlworld(csv, source_name="simulated"))
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    # 2. kiểm tra dữ liệu (cùng bộ kiểm tra dùng cho AMLWorld)
    rep = step("2_validation", lambda: validate_raw_csv(csv))
    fails = {k: v for k, v in rep["checks"].items() if v["status"] == "FAIL"}
    # 3. đặc trưng
    model = joblib.load(MODEL)
    feats = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else \
        json.loads((VAL_SCORES.with_suffix(".json")).read_text())["features"]
    X_ = step("3_features", lambda: build_features(df, feats))
    # 4. phát hiện bằng mô hình (ngưỡng cố định từ val)
    th_m, th_c = medium_threshold()
    score = step("4_ai_detection", lambda: model.predict_proba(X_[feats].to_numpy(np.float32))[:, 1])
    df["score"] = score
    df["level"] = np.where(score >= th_c, "critical", np.where(score >= th_m, "medium", "low"))
    # 5. phát hiện mẫu mạng lưới (Phase 4) — neo vào giao dịch bị cảnh báo
    cfg = load_config()
    cfg["chain"]["seed_min_score"] = th_m
    g = TemporalGraph.from_frame(df, usd=df["amount"].to_numpy(), score=score)
    subs = step("5_graph_patterns", lambda: detect.run(g, cfg))
    # 6. cảnh báo
    alerts = df[df["level"] != "low"].sort_values("score", ascending=False)
    svc = CaseService(workdir / "e2e_cases.sqlite")
    key = lambda r: f"{r.account_id}|{r.counterparty_id}|{pd.Timestamp(r.timestamp):%Y-%m-%dT%H:%M}|{r.amount:.2f}"  # noqa: E731
    alert_ids = step("6_alert_generation", lambda: [
        svc.register_alert("system", key(r), account_id=r.account_id, counterparty_id=r.counterparty_id,
                           tx_time=r.timestamp, amount=float(r.amount), currency=r.currency, score=float(r.score),
                           level=r.level, model="GBDT M2s (Phase 3)") for r in alerts.head(20).itertuples()])
    if not alert_ids:
        raise RuntimeError("Mô hình không cảnh báo giao dịch nào trên dữ liệu mô phỏng.")
    top = alerts.iloc[0]
    sg = [s for s in subs if top["account_id"] in s["roles"] or top["counterparty_id"] in s["roles"]]
    accounts = sorted({top["account_id"], top["counterparty_id"]} | {a for s in sg[:1] for a in s["roles"]})
    tx_rows = df[df["account_id"].isin(accounts) | df["counterparty_id"].isin(accounts)]
    # 7–13. hồ sơ → điều tra → rà soát → phê duyệt → STR → xuất → đóng
    cid = step("7_case_creation", lambda: svc.create_case(
        "system", "INTERNAL_DETECTION", f"[MÔ PHỎNG] Cảnh báo {alert_ids[0]}", priority="Khẩn", accounts=accounts,
        tx_keys=[key(r) for r in tx_rows.itertuples()][:50], alert_ids=[alert_ids[0]], source_ref=alert_ids[0],
        subgraph_ids=[s["id"] for s in sg[:3]], source_detail={"Nguồn": "E2E Phase 8 — dữ liệu MÔ PHỎNG"}))
    step("8_case_assignment", lambda: (svc.act("u_mgr", cid, "start_assessment"),
                                      svc.act("u_mgr", cid, "assign", assignee="u_inv1", reason="E2E")))

    def investigate():
        svc.act("u_inv1", cid, "start_investigation")
        svc.add_note("u_inv1", cid, f"{len(sg)} mạng con liên quan; tiền vào rồi chuyển tiếp nhanh", kind="Nhận định")
        svc.add_evidence("u_inv1", cid, "sao_ke_mo_phong.csv", tx_rows.head(50).to_csv(index=False).encode())
        svc.act("u_inv1", cid, "complete_investigation", conclusion="STR", findings="[MÔ PHỎNG] Gom rồi tỏa nhanh qua trung gian.")
        svc.act("u_inv1", cid, "submit_review")
    step("9_investigation", investigate)
    step("10_human_review", lambda: svc.act("u_rev", cid, "review_pass", reason="E2E: đủ căn cứ"))
    step("11_approval", lambda: svc.act("u_mgr", cid, "approve", reason="E2E: đồng ý lập STR"))
    strs = STRService(svc)
    ev = {"transactions": [{"tx_key": key(r), "time": pd.Timestamp(r.timestamp).isoformat(), "from_account": r.account_id,
                            "to_account": r.counterparty_id, "amount": float(r.amount), "currency": r.currency,
                            "score": float(r.score), "level": r.level, "in_case": True} for r in tx_rows.head(200).itertuples()],
          "network": {"edges": [{"src": a, "dst": b, "amount": float(v), "count": 1}
                                for (a, b), v in tx_rows.groupby(["account_id", "counterparty_id"], observed=True)["amount"].sum().items()],
                      "subgraphs": [{"id": s["id"], "pattern": s["type"], "accounts": s["n_accounts"], "nri": None} for s in sg[:5]]},
          "indicators": [{"source": "network", "text": f"Mạng con {s['id']} kiểu {s['type']}"} for s in sg[:5]],
          "data_basis": "DỮ LIỆU MÔ PHỎNG (src/simulation) — kiểm thử đầu-cuối Phase 8"}

    def draft():
        svc.act("u_inv1", cid, "start_str_draft")
        rid = strs.create_report("u_inv1", cid, ev)
        strs.edit("u_inv1", rid, {"subject_name": "Đối tượng MÔ PHỎNG", "subject_id": "SIM0000001",
                                  "subject_address": "Không áp dụng (mô phỏng)",
                                  "narrative": "Nhiều nguồn chuyển vào một tài khoản trung gian rồi tỏa đi nhiều đích trong vài giờ.",
                                  "suspicion_reason": "Gom rồi tỏa nhanh, không rõ mục đích kinh tế."})
        return rid
    rid = step("12_str_draft", draft)
    for u, a in [("u_inv1", "submit_for_review"), ("u_rev", "review_pass"), ("u_mgr", "approve"), ("u_mgr", "mark_ready")]:
        strs.act(u, rid, a, "E2E")

    def export():
        r, case = strs.get(rid), svc.get_case(cid)
        users = {u["user_id"]: u["name"] for u in svc.users()}
        png = X.network_png(r["content"]["sections"]["network_diagram"]["edges"], case["accounts"])
        dx = X.to_docx(r, case, users, png)
        pdf = X.to_pdf(r, case, users, png) if with_pdf and X.font_paths() else None
        att = {e["evidence_id"]: svc.evidence_content("u_mgr", cid, e["evidence_id"]) for e in case["evidence"]}
        z = X.package_zip(r, case, users, att, png, dx, pdf)
        strs.record_export("u_mgr", rid, "ZIP", z)
        return {"docx": len(dx), "pdf": len(pdf or b""), "zip": len(z)}
    sizes = step("13_report_export", export)
    step("14_case_closure", lambda: (strs.act("u_mgr", rid, "submit_simulated", "E2E nộp mô phỏng"),
                                     strs.act("u_mgr", rid, "archive")))
    case = svc.get_case(cid)
    final_report = strs.get(rid)["status"]
    n_audit = len(svc.audit("u_mgr", cid, limit=1000))
    svc.conn.close()
    inj = df.index[df["account_id"].str.match(r"B9\d\d_") & df["counterparty_id"].str.match(r"B9\d\d_")]  # ngân hàng 900+ = mẫu bơm
    return {
        "data": "MÔ PHỎNG (src/simulation/patterns.py): nền + kịch bản A (gom-tỏa) + B (chuỗi nhiều tầng)",
        "rows": len(df), "validation_fail_checks": list(fails), "n_features": len(feats),
        "alerts": {"medium_or_above": int((df["level"] != "low").sum()), "critical": int((df["level"] == "critical").sum()),
                   "injected_rows": int(len(inj)), "injected_flagged": int((df.loc[inj, "level"] != "low").sum()) if len(inj) else 0},
        "subgraphs": {t: sum(s["type"] == t for s in subs) for t in sorted({s["type"] for s in subs})},
        "case_id": cid, "report_id": rid, "final_case_status": case["status"],
        "final_report_status": final_report, "export_bytes": sizes, "audit_rows": n_audit, "timings_s": T,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        res = run_e2e(Path(d))
    out = ROOT / "reports" / "phase_08_validation" / "e2e_run.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
