"""FA 2.0 Phase 8, Task 4 — kiểm thử đầu-cuối trên dữ liệu MÔ PHỎNG: giao dịch thô → … → đóng hồ sơ.

Cần mô hình M2s của Phase 3 (models/fa2_phase3/, không đưa lên git) và điểm val để lấy ngưỡng; thiếu thì bỏ qua.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import phase8_e2e as E  # noqa: E402

pytestmark = pytest.mark.skipif(not (E.MODEL.exists() and E.VAL_SCORES.exists()),
                                reason="Thiếu mô hình M2s / điểm val của Phase 3 (dữ liệu local).")


def test_quy_trinh_dau_cuoi_tren_du_lieu_mo_phong(tmp_path):
    res = E.run_e2e(tmp_path, with_pdf=False)
    expected = ["1_ingestion", "2_validation", "3_features", "4_ai_detection", "5_graph_patterns", "6_alert_generation",
                "7_case_creation", "8_case_assignment", "9_investigation", "10_human_review", "11_approval",
                "12_str_draft", "13_report_export", "14_case_closure"]
    assert list(res["timings_s"]) == expected
    assert res["validation_fail_checks"] == []
    assert res["n_features"] == 42
    assert res["alerts"]["medium_or_above"] > 0 and res["subgraphs"]
    assert res["final_case_status"] == "CLOSED" and res["final_report_status"] == "ARCHIVED"
    assert res["export_bytes"]["docx"] > 0 and res["export_bytes"]["zip"] > 0
    assert res["audit_rows"] >= 20
    assert "MÔ PHỎNG" in res["data"]


def test_du_lieu_mo_phong_duoc_danh_dau():
    from src.simulation import patterns as SP

    df = SP.combine(SP.background(days=2, tx_per_day=50), SP.fan_in_fan_out(), SP.layered_chain())
    assert df["simulated"].all() and df["account_id"].str.startswith("SIM").all()
    a = df[df["sim_pattern"].str.startswith("A:")]
    assert a["account_id"].nunique() >= 8 + 1 and (a["sim_role"] == "destination").sum() == 8
    b = df[df["sim_pattern"].str.startswith("B:")]
    assert b["account_id"].nunique() >= 1 + 3 * 1 and len(b) >= 4
