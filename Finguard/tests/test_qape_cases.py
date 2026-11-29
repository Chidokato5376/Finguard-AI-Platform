"""FA 2.0 Phase 7 — QAPE phân bổ hồ sơ: ước tính theo cấu hình, ràng buộc bắt buộc / quỹ giờ, so sánh 6 phương pháp."""

from __future__ import annotations

import pytest

from src.qape.case_allocation import (CaseTask, Investigator, enrich, evaluate, load_config, lp_bound, run_all,
                                      solve_fifo, solve_greedy, solve_ilp, solve_priority, solve_qubo_sa, synthetic_batch)
from src.qape.qubo import Alert


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _t(cfg, cid, pri="Trung bình", src="INTERNAL_DETECTION", acc=1, tx=0, days=None, rec="2026-11-01T00:00"):
    return enrich(CaseTask(cid, pri, src, rec, n_accounts=acc, n_transactions=tx, days_left=days), cfg)


def test_uoc_tinh_theo_cau_hinh(cfg):
    a = _t(cfg, "a", acc=1)
    b = _t(cfg, "b", src="EXTERNAL_REQUEST", acc=6, tx=20)
    assert a.hours == cfg["effort"]["base_hours"]["INTERNAL_DETECTION"] + cfg["effort"]["per_account"]
    assert b.complexity == "Phức tạp" and b.hours > a.hours
    assert a.score == cfg["priority_score"]["Trung bình"] and a.urgency == 1.0
    assert _t(cfg, "c", days=-1).urgency == cfg["urgency"]["overdue"]
    assert _t(cfg, "d", pri="Khẩn").mandatory and _t(cfg, "e", days=0).mandatory and not a.mandatory
    assert (b.hours * 2) == int(b.hours * 2)                          # bội số 0,5 giờ


def test_alert_mandatory_giu_tuong_thich():
    assert Alert("x", 95, 1, 1).is_critical and not Alert("y", 50, 1, 1).is_critical
    assert Alert("z", 50, 1, 1, mandatory=True).is_critical and not Alert("w", 95, 1, 1, mandatory=False).is_critical


def test_moi_phuong_phan_khong_vuot_quy_gio(cfg):
    tasks, invs = synthetic_batch(30, 4, 1.5, cfg, seed=3)
    for a in run_all(tasks, invs, cfg, which=["fifo", "priority", "greedy", "ilp", "qubo_sa"]):
        assert a.metrics["capacity_violations"] == 0, a.solver
        assert set(a.assignments) <= {t.case_id for t in tasks}


def test_ho_so_bat_buoc_luon_duoc_giao_tru_fifo(cfg):
    tasks, invs = synthetic_batch(40, 4, 1.6, cfg, seed=2)
    res = {a.solver.split()[0]: a for a in run_all(tasks, invs, cfg, which=["priority", "greedy", "ilp", "qubo_sa"])}
    for k in ("Ưu", "Greedy", "ILP", "QUBO-SA"):
        assert res[k].metrics["mandatory_violations"] == 0, k
        assert res[k].metrics["constraints_satisfied"], k


def test_ilp_toi_uu_tren_lo_nho_va_khong_vuot_can_lp(cfg):
    tasks, invs = synthetic_batch(20, 3, 1.4, cfg, seed=5)
    out = run_all(tasks, invs, cfg, which=["fifo", "priority", "greedy", "ilp", "qubo_sa"])
    ilp = next(a for a in out if a.solver.startswith("ILP"))
    assert ilp.status == "optimal"
    ub = lp_bound(tasks, invs)
    for a in out:
        assert a.metrics["objective"] <= ilp.metrics["objective"] + 1e-6
        assert a.metrics["objective"] <= ub + 1e-6


def test_fifo_theo_thu_tu_den(cfg):
    tasks = [_t(cfg, f"c{i}", rec=f"2026-11-0{i + 1}T00:00") for i in range(4)]
    inv = [Investigator("k", "K", tasks[0].hours * 2)]
    assert set(solve_fifo(tasks, inv, cfg).assignments) == {"c0", "c1"}


def test_uu_tien_va_greedy(cfg):
    lo = _t(cfg, "lo", pri="Thấp", rec="2026-11-01T00:00")
    hi = _t(cfg, "hi", pri="Cao", rec="2026-11-02T00:00")
    inv = [Investigator("k", "K", hi.hours)]
    assert set(solve_priority([lo, hi], inv, cfg).assignments) == {"hi"}
    assert set(solve_greedy([lo, hi], inv, cfg).assignments) == {"hi"}


def test_bat_buoc_vuot_quy_gio_bao_infeasible(cfg):
    tasks = [_t(cfg, f"m{i}", pri="Khẩn", acc=4) for i in range(3)]
    inv = [Investigator("k", "K", tasks[0].hours * 1.5)]
    a = solve_ilp(tasks, inv, cfg)
    assert a.status == "infeasible" and len(a.assignments) == 1
    assert not evaluate(a, tasks, inv, cfg)["constraints_satisfied"]


def test_qubo_sa_dung_lai_mo_dun_qape(cfg):
    tasks, invs = synthetic_batch(12, 2, 1.3, cfg, seed=7)
    a = solve_qubo_sa(tasks, invs, cfg, seed=1)
    assert "QUBO" in a.note and evaluate(a, tasks, invs, cfg)["capacity_violations"] == 0


def test_qaoa_bo_qua_lo_lon(cfg):
    tasks, invs = synthetic_batch(cfg["solvers"]["qaoa_max_cases"] + 1, 2, 1.2, cfg)
    a = run_all(tasks, invs, cfg, which=["qaoa", "ilp"])[0]
    assert a.status == "skipped" and a.assignments == {}


def test_chi_so_benchmark_day_du(cfg):
    tasks, invs = synthetic_batch(10, 2, 1.3, cfg, seed=1)
    m = run_all(tasks, invs, cfg, which=["greedy", "ilp"])[0].metrics
    for k in ("cases_processed", "high_risk_prioritized", "workload_hours", "constraints_satisfied", "runtime_s",
              "quality_vs_ilp", "quality_vs_lp_bound"):
        assert k in m
