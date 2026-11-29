"""FA 2.0 Phase 8, Task 6 — đo hiệu năng trên máy của nhóm (ghi rõ có cắm sạc hay không).

Đo trực tiếp (val HI-Medium, KHÔNG đọc test):
  * xử lý dữ liệu: tính 7 mô-đun đặc trưng của M2s cho 500.000 giao dịch val;
  * suy luận mô hình: GBDT M2s trên 1.000.000 giao dịch val;
  * dựng đồ thị + phân tích mạng lưới: khung 3 giờ của web (233.762 GD) và cả val;
  * truy xuất hồ sơ: CSDL 500 hồ sơ;
  * tạo báo cáo: DOCX / PDF / ZIP cho một báo cáo STR;
  * tải ứng dụng: AppTest từng trang (nguội / ấm).

    python -X utf8 scripts/phase8_performance.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "reports" / "phase_08_validation"
PROC = ROOT / "data" / "processed_hi_medium"


def timed(fn, repeat: int = 1):
    best, res = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t0)
    return best, res


def power() -> str:
    try:
        s = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        return {"2": "cắm sạc", "1": "chạy pin"}.get(s, s or "không rõ")
    except OSError:
        return "không rõ"


def main() -> int:
    import joblib

    from scripts.phase8_e2e import MODULES
    from src.data.scenarios import REGISTRY
    from src.data.scenarios.fx import to_usd
    from src.data.scenarios.store import read_split
    from src.data.scenarios.stream import Stream
    from src.network import detect
    from src.network.graph import TemporalGraph, load_config

    R = {"machine": {"cpu": platform.processor(), "python": platform.python_version(), "power": power(),
                     "date": time.strftime("%Y-%m-%d %H:%M")}}
    m = joblib.load(ROOT / "models" / "fa2_phase3" / "HI-Medium" / "G_M2s.joblib")
    feats = json.loads((ROOT / "reports/phase_03_detection/scores/HI-Medium/G_M2s.json").read_text())["features"]

    # 1. xử lý dữ liệu — 500k giao dịch val (đặc trưng tính trên đoạn này, không nối lịch sử: chỉ đo tốc độ)
    val = read_split(PROC / "amlworld_val.parquet", ["account_id", "counterparty_id", "timestamp", "amount", "currency",
                                                    "channel"]).iloc[:500_000]
    rates = json.loads((PROC / "scenarios" / "fx_rates.json").read_text())
    rates = rates.get("rates", rates)
    val["amount_usd"] = to_usd(val["amount"].to_numpy(), val["currency"], rates)

    def feat():
        s = Stream.from_frame(val)
        return {k: v for n in MODULES for k, v in REGISTRY[n].compute(s).items()}
    t, cols = timed(feat)
    R["data_processing"] = {"rows": len(val), "modules": MODULES, "n_features": len(cols), "seconds": round(t, 2),
                            "us_per_tx": round(1e6 * t / len(val), 2),
                            "reference_full_pipeline_hi_medium_s": 517.5,
                            "reference_note": "Phase 2: toàn bộ 17 mô-đun trên 31,9 triệu GD HI-Medium (manifest)"}

    # 2. suy luận
    x = read_split(PROC / "amlworld_val.parquet", feats).iloc[:1_000_000][feats].to_numpy(np.float32)
    t, _ = timed(lambda: m.predict_proba(x)[:, 1], repeat=3)
    t1, _ = timed(lambda: m.predict_proba(x[:1])[:, 1], repeat=20)
    R["model_inference"] = {"model": "GBDT M2s (42 cột)", "batch_rows": len(x), "batch_seconds": round(t, 3),
                            "us_per_tx_batch": round(1e6 * t / len(x), 3), "single_tx_ms": round(1e3 * t1, 2)}

    # 3. đồ thị + mạng lưới: khung web và toàn val
    cfg = load_config()
    full = read_split(PROC / "amlworld_val.parquet", ["account_id", "counterparty_id", "timestamp", "amount", "currency",
                                                     "channel"])
    full["usd"] = to_usd(full["amount"].to_numpy(), full["currency"], rates)
    sc = np.load(ROOT / "reports/phase_03_detection/scores/HI-Medium/G_M2s.npy").astype(np.float64)
    for name, mask in (("web_window_3h", (full["timestamp"] >= "2022-09-13 09:00") & (full["timestamp"] < "2022-09-13 12:00")),
                       ("val_full", np.ones(len(full), bool))):
        f = full.loc[mask].reset_index(drop=True)
        s = sc[np.asarray(mask)]
        tg, graph = timed(lambda: TemporalGraph.from_frame(f, usd=f["usd"].to_numpy(), score=s))
        timings = {}
        td, subs = timed(lambda: detect.run(graph, cfg, timings))
        R[f"graph_{name}"] = {"edges": len(graph.edges), "build_seconds": round(tg, 2), "network_analysis_seconds": round(td, 2),
                              "subgraphs": len(subs), "detail_s": {k: round(v, 2) for k, v in timings.items()
                                                                   if isinstance(v, float)}}

    # 4. truy xuất hồ sơ
    from src.cases import CaseService
    from src.reporting import STRService
    from src.reporting import export as X

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        svc = CaseService(Path(d) / "perf.sqlite")
        rng = np.random.default_rng(0)
        for i in range(500):
            svc.create_case("u_inv1", "MANUAL_REFERRAL", f"Hồ sơ {i}", accounts=[f"B{i}_x", f"B{i}_y"],
                            tx_keys=[f"k{i}_{j}" for j in range(int(rng.integers(1, 30)))])
        ids = [c["case_id"] for c in svc.list_cases("u_mgr")]
        tl, _ = timed(lambda: svc.list_cases("u_mgr"), repeat=5)
        tg_, _ = timed(lambda: [svc.get_case(c, "u_mgr") for c in ids[:100]], repeat=3)
        R["case_retrieval"] = {"cases_in_db": len(ids), "list_all_ms": round(1e3 * tl, 1), "get_case_ms": round(10 * tg_, 2)}

        # 5. tạo báo cáo (dùng kết quả E2E để có báo cáo thật trên dữ liệu mô phỏng)
        from scripts.phase8_e2e import run_e2e
        (Path(d) / "e2e").mkdir()
        res = run_e2e(Path(d) / "e2e", with_pdf=True)
        svc2 = CaseService(Path(d) / "e2e" / "e2e_cases.sqlite")
        strs = STRService(svc2)
        r, case = strs.get(res["report_id"]), svc2.get_case(res["case_id"])
        users = {u["user_id"]: u["name"] for u in svc2.users()}
        tp, png = timed(lambda: X.network_png(r["content"]["sections"]["network_diagram"]["edges"], case["accounts"]))
        td_, dx = timed(lambda: X.to_docx(r, case, users, png), repeat=3)
        tpdf, pdf = timed(lambda: X.to_pdf(r, case, users, png), repeat=3)
        tz, z = timed(lambda: X.package_zip(r, case, users, {}, png, dx, pdf), repeat=3)
        R["report_generation"] = {"transactions_in_report": len(r["content"]["sections"]["related_transactions"]["rows"]),
                                  "network_png_s": round(tp, 3), "docx_s": round(td_, 3), "pdf_s": round(tpdf, 3),
                                  "zip_s": round(tz, 3), "sizes_kb": {"docx": len(dx) // 1024, "pdf": len(pdf) // 1024,
                                                                      "zip": len(z) // 1024}}
        R["e2e_timings_s"] = res["timings_s"]
        svc.conn.close()
        svc2.conn.close()

        # 6. tải ứng dụng (AppTest, CSDL riêng)
        os.environ["FINGUARD_CASE_DB"] = str(Path(d) / "app.sqlite")
        sys.path.insert(0, str(ROOT / "prototype"))
        import cases, core, inference, investigation, str_ui  # noqa: E401,F401
        from streamlit.testing.v1 import AppTest

        pages = {}
        for p in ["app.py", "views/overview.py", "views/alert_center.py", "views/case_workspace.py",
                  "views/investigation.py", "views/str_reports.py", "views/case_allocation.py"]:
            times = []
            for _ in range(2):
                at = AppTest.from_file(str(ROOT / "prototype" / p), default_timeout=300)
                at.session_state["user"] = "u_mgr"
                t0 = time.perf_counter()
                at.run()
                times.append(round(time.perf_counter() - t0, 2))
            pages[p] = {"first_s": times[0], "second_s": times[1], "errors": len(at.exception)}
        R["application_loading"] = pages

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "performance.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
