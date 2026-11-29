"""QAPE theo HỒ SƠ — phân bổ hồ sơ chưa phân công cho cán bộ điều tra (FA 2.0 Phase 7, Task 4–5).

Bài toán (nhiều "ba lô" — mỗi cán bộ một quỹ giờ):
    max  Σ_c Σ_k v_c · x_ck          v_c = r_c · u_c   (ưu tiên rủi ro × khẩn cấp theo hạn)
    s.t. Σ_k x_ck ≤ 1                 mỗi hồ sơ tối đa một cán bộ
         Σ_c h_c · x_ck ≤ R_k         giờ ước tính ≤ quỹ giờ còn lại của cán bộ k
         Σ_k x_ck = 1  ∀c bắt buộc    (Khẩn / sắp đến hạn — cấu hình)

Sáu phương pháp:
  * FIFO / FCFS, ưu tiên (heuristic), greedy (v/h), ILP (PuLP/CBC, nghiệm tối ưu tham chiếu) — giải trực tiếp bài toán trên;
  * QUBO-SA, QAOA — TẬN DỤNG mô-đun QAPE hiện có (src/qape/qubo.py, solvers.py): bước 1 chọn hồ sơ trên QUBO với
    ngân sách = tổng quỹ giờ (nới lỏng quỹ từng người), bước 2 xếp hồ sơ đã chọn cho cán bộ bằng best-fit giảm dần.
    QAOA là thử nghiệm, chỉ chạy lô rất nhỏ trên mô phỏng — KHÔNG khẳng định lợi thế lượng tử.

Kết quả là ĐỀ XUẤT; con người quyết định phân công (CaseService.act "assign").
Mọi tham số (giờ ước tính, hạn, quỹ giờ, quy tắc bắt buộc) nằm trong config/fa2_qape_cases.yaml và là giả định.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "fa2_qape_cases.yaml"


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path or os.environ.get("FINGUARD_QAPE_CASES") or DEFAULT_CONFIG)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class CaseTask:
    case_id: str
    priority: str
    source_type: str
    received_at: str
    n_accounts: int = 1
    n_transactions: int = 0
    n_alerts: int = 0
    has_network: bool = False
    days_left: int | None = None        # ngày làm việc tới hạn; None = không có hạn
    # dẫn xuất từ cấu hình (enrich)
    score: float = 0.0
    hours: float = 0.0
    complexity: str = ""
    urgency: float = 1.0
    mandatory: bool = False

    @property
    def value(self) -> float:
        return self.score * self.urgency


@dataclass(frozen=True)
class Investigator:
    user_id: str
    name: str
    capacity: float                      # giờ còn lại trong kỳ


@dataclass
class Allocation:
    solver: str
    assignments: dict[str, str]          # case_id -> user_id
    runtime: float
    status: str = "ok"                   # ok | optimal | infeasible | skipped | error
    note: str = ""
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------- ước tính & làm giàu
def enrich(task: CaseTask, cfg: dict) -> CaseTask:
    e = cfg["effort"]
    cscore = task.n_accounts + 0.2 * task.n_transactions + 2 * task.has_network + 2 * (task.source_type == "EXTERNAL_REQUEST")
    label, mult = "Đơn giản", 1.0
    for lo, lab, m in e["complexity"]["levels"]:
        if cscore >= lo:
            label, mult = lab, m
    hours = (e["base_hours"][task.source_type] + e["per_account"] * task.n_accounts + e["per_transaction"] * task.n_transactions
             + e["per_alert"] * task.n_alerts) * mult
    hours = round(min(hours, e["max_hours"]) * 2) / 2          # bội số 0,5 giờ
    u = cfg["urgency"]
    if task.days_left is None:
        urg = 1.0
    elif task.days_left < 0:
        urg = u["overdue"]
    else:
        urg = 1 + u["max_boost"] * min(max((u["horizon_days"] - task.days_left) / u["horizon_days"], 0), 1)
    m = cfg["mandatory"]
    mand = (task.priority in m["priorities"] or task.source_type in (m.get("sources") or [])
            or (task.days_left is not None and task.days_left <= m["due_within_days"]))
    return CaseTask(**{**task.__dict__, "score": float(cfg["priority_score"][task.priority]), "hours": max(hours, 0.5),
                       "complexity": label, "urgency": round(urg, 3), "mandatory": bool(mand)})


def capacity_of(cfg: dict) -> float:
    c = cfg["capacity"]
    return c["period_days"] * c["hours_per_day"]


# ---------------------------------------------------------------- chỉ số (Task 5)
def evaluate(alloc: Allocation, tasks: list[CaseTask], invs: list[Investigator], cfg: dict, best: float | None = None,
             bound: float | None = None) -> dict:
    T = {t.case_id: t for t in tasks}
    load = {i.user_id: 0.0 for i in invs}
    for c, k in alloc.assignments.items():
        load[k] += T[c].hours
    cap = {i.user_id: i.capacity for i in invs}
    over = [k for k in load if load[k] > cap[k] + 1e-9]
    mand = [t.case_id for t in tasks if t.mandatory]
    miss_mand = [c for c in mand if c not in alloc.assignments]
    high = [t.case_id for t in tasks if t.score >= cfg["high_risk_min_score"]]
    obj = sum(T[c].value for c in alloc.assignments)
    return {
        "cases_total": len(tasks), "cases_processed": len(alloc.assignments),
        "high_risk_total": len(high), "high_risk_prioritized": sum(c in alloc.assignments for c in high),
        "mandatory_total": len(mand), "mandatory_assigned": len(mand) - len(miss_mand),
        "workload_hours": round(sum(load.values()), 2), "capacity_hours": round(sum(cap.values()), 2),
        "utilization": round(sum(load.values()) / max(sum(cap.values()), 1e-9), 4),
        "capacity_violations": len(over), "mandatory_violations": len(miss_mand),
        "constraints_satisfied": not over and not miss_mand,
        "objective": round(obj, 3), "quality_vs_ilp": None if not best else round(obj / best, 4),
        "quality_vs_lp_bound": None if not bound else round(obj / bound, 4),
        "runtime_s": round(alloc.runtime, 4),
    }


# ---------------------------------------------------------------- xếp vào cán bộ
def _place(order: list[CaseTask], invs: list[Investigator], rule: str = "most_room") -> dict[str, str]:
    """Xếp tuần tự: most_room — cán bộ còn nhiều giờ nhất (cân tải); best_fit — cán bộ còn ít giờ nhất mà vẫn vừa."""
    room = {i.user_id: i.capacity for i in invs}
    out = {}
    for t in order:
        fits = [k for k in room if room[k] + 1e-9 >= t.hours]
        if not fits:
            continue
        k = max(fits, key=lambda x: room[x]) if rule == "most_room" else min(fits, key=lambda x: room[x])
        out[t.case_id] = k
        room[k] -= t.hours
    return out


def solve_fifo(tasks, invs, cfg) -> Allocation:
    t0 = time.perf_counter()
    a = _place(sorted(tasks, key=lambda t: (t.received_at, t.case_id)), invs)
    return Allocation("FIFO / FCFS", a, time.perf_counter() - t0)


def solve_priority(tasks, invs, cfg) -> Allocation:
    t0 = time.perf_counter()
    order = sorted(tasks, key=lambda t: (not t.mandatory, -t.score, 999 if t.days_left is None else t.days_left, t.received_at))
    return Allocation("Ưu tiên (heuristic)", _place(order, invs), time.perf_counter() - t0)


def solve_greedy(tasks, invs, cfg) -> Allocation:
    t0 = time.perf_counter()
    order = sorted(tasks, key=lambda t: (not t.mandatory, -t.value / t.hours))
    return Allocation("Greedy (giá trị/giờ)", _place(order, invs, "best_fit"), time.perf_counter() - t0)


def _model(tasks, invs, hard: bool, relax: bool = False):
    import pulp

    cat = "Continuous" if relax else "Binary"
    p = pulp.LpProblem("QAPE_cases", pulp.LpMaximize)
    x = {(t.case_id, i.user_id): pulp.LpVariable(f"x_{n}_{m}", 0, 1, cat=cat)
         for n, t in enumerate(tasks) for m, i in enumerate(invs)}
    miss = {} if hard else {t.case_id: pulp.LpVariable(f"miss_{n}", 0, 1, cat=cat) for n, t in enumerate(tasks) if t.mandatory}
    big = 10 * sum(t.value for t in tasks) + 1
    p += pulp.lpSum(t.value * x[t.case_id, i.user_id] for t in tasks for i in invs) - big * pulp.lpSum(miss.values())
    for t in tasks:
        s = pulp.lpSum(x[t.case_id, i.user_id] for i in invs)
        if t.mandatory:
            p += (s == 1) if hard else (s + miss[t.case_id] == 1)
        else:
            p += s <= 1
    for i in invs:
        p += pulp.lpSum(t.hours * x[t.case_id, i.user_id] for t in tasks) <= i.capacity
    return p, x


def lp_bound(tasks, invs) -> float | None:
    """Cận trên từ nới lỏng tuyến tính (LP) — đo khoảng cách tối ưu của MỌI bộ giải kể cả khi ILP chưa chứng minh tối ưu."""
    import pulp

    p, _ = _model(tasks, invs, hard=True, relax=True)
    p.solve(pulp.PULP_CBC_CMD(msg=False))
    return float(pulp.value(p.objective)) if pulp.LpStatus[p.status] == "Optimal" else None


def solve_ilp(tasks, invs, cfg) -> Allocation:
    """ILP chính xác (PuLP/CBC), khởi động ấm từ nghiệm greedy; có giới hạn thời gian (cấu hình).
    Bài toán nhiều ba lô có nhiều nghiệm đối xứng nên lô lớn có thể dừng ở giới hạn — khi đó ghi rõ "chưa chứng minh tối ưu"."""
    import pulp

    t0 = time.perf_counter()
    warm = solve_greedy(tasks, invs, cfg).assignments
    lim = cfg["solvers"]["ilp_time_limit_s"]

    def run(hard):
        p, x = _model(tasks, invs, hard)
        for (c, k), v in x.items():
            v.setInitialValue(1 if warm.get(c) == k else 0)
        p.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=lim, gapRel=1e-4, warmStart=True))
        return p, x

    p, x = run(True)
    status, note = "optimal", ""
    if p.sol_status == pulp.LpSolutionIntegerFeasible:
        status, note = "time_limit", f"Dừng ở giới hạn {lim} s — nghiệm khả thi tốt nhất (khởi động từ greedy), chưa chứng minh tối ưu."
    elif p.sol_status != pulp.LpSolutionOptimal:
        # hồ sơ bắt buộc vượt quỹ giờ: báo infeasible và đưa nghiệm nới lỏng (bỏ ít hồ sơ bắt buộc nhất)
        p, x = run(False)
        status, note = "infeasible", "Hồ sơ bắt buộc vượt quỹ giờ — nghiệm nới lỏng, cần lãnh đạo bổ sung nguồn lực / giãn hạn."
    a = {c: k for (c, k), v in x.items() if (v.value() or 0) > 0.5}
    if status == "time_limit":
        V = {t.case_id: t.value for t in tasks}
        if sum(V[c] for c in warm) > sum(V[c] for c in a):   # CBC có thể bỏ qua nghiệm khởi động — giữ nghiệm tốt hơn
            a, note = dict(warm), note + " CBC chưa vượt nghiệm khởi động greedy nên giữ nghiệm greedy."
    return Allocation("ILP (PuLP/CBC)", rebalance(a, tasks, invs), time.perf_counter() - t0, status, note)


def rebalance(assign: dict[str, str], tasks, invs) -> dict[str, str]:
    """Giữ nguyên TẬP hồ sơ được chọn (giá trị mục tiêu không đổi), xếp lại cho cân tải: hồ sơ lớn trước, giao người còn
    nhiều giờ nhất. Chỉ dùng khi mọi hồ sơ vẫn vừa quỹ — nếu không, giữ phương án gốc."""
    chosen = sorted((t for t in tasks if t.case_id in assign), key=lambda t: (-t.hours, t.case_id))
    alt = _place(chosen, invs, "most_room")
    if len(alt) != len(assign):
        return assign
    util = lambda a: max((sum(t.hours for t in tasks if a.get(t.case_id) == i.user_id) / i.capacity  # noqa: E731
                          for i in invs if i.capacity > 0), default=0)
    return alt if util(alt) < util(assign) else assign


def _as_alerts(tasks):
    from src.qape.qubo import Alert

    return [Alert(alert_id=t.case_id, risk_score=t.score, cost=t.hours, urgency=t.urgency, mandatory=t.mandatory) for t in tasks]


def _two_stage(name, selector, tasks, invs, cfg, **kw) -> Allocation:
    t0 = time.perf_counter()
    T = {t.case_id: t for t in tasks}
    res = selector(_as_alerts(tasks), sum(i.capacity for i in invs), cost_scale=2.0, **kw)
    chosen = sorted((T[c] for c in res.selected_alert_ids), key=lambda t: (not t.mandatory, -t.hours))
    a = _place(chosen, invs, "best_fit")
    lost = len(chosen) - len(a)
    note = f"Bước 1 chọn {len(chosen)} hồ sơ trên QUBO (ngân sách = tổng quỹ giờ); bước 2 xếp best-fit"
    note += f", {lost} hồ sơ không vừa quỹ từng người." if lost else "."
    return Allocation(name, a, time.perf_counter() - t0, "ok", note)


def solve_qubo_sa(tasks, invs, cfg, seed: int = 42) -> Allocation:
    from src.qape.solvers import solve_simulated_annealing

    return _two_stage("QUBO-SA (dwave-neal)", solve_simulated_annealing, tasks, invs, cfg,
                      num_reads=cfg["solvers"]["sa_num_reads"], seed=seed)


def solve_qaoa_cases(tasks, invs, cfg, seed: int = 42) -> Allocation:
    if len(tasks) > cfg["solvers"]["qaoa_max_cases"]:
        return Allocation("QAOA (thử nghiệm)", {}, 0.0, "skipped",
                          f"Lô {len(tasks)} hồ sơ > {cfg['solvers']['qaoa_max_cases']} — vượt giới hạn mô phỏng statevector.")
    try:
        from src.qape.solvers import solve_qaoa
    except ImportError:
        return Allocation("QAOA (thử nghiệm)", {}, 0.0, "skipped", "Chưa cài qiskit.")
    try:
        return _two_stage("QAOA (thử nghiệm)", solve_qaoa, tasks, invs, cfg, seed=seed)
    except (ImportError, ValueError) as e:
        return Allocation("QAOA (thử nghiệm)", {}, 0.0, "skipped", str(e)[:200])


SOLVERS = {"fifo": solve_fifo, "priority": solve_priority, "greedy": solve_greedy, "ilp": solve_ilp,
           "qubo_sa": solve_qubo_sa, "qaoa": solve_qaoa_cases}


def run_all(tasks: list[CaseTask], invs: list[Investigator], cfg: dict, which=None, seed: int = 42) -> list[Allocation]:
    which = which or list(SOLVERS)
    out = []
    for k in which:
        fn = SOLVERS[k]
        try:
            a = fn(tasks, invs, cfg, seed=seed) if k in ("qubo_sa", "qaoa") else fn(tasks, invs, cfg)
        except Exception as e:  # noqa: BLE001 — một bộ giải lỗi không làm hỏng cả bảng so sánh
            a = Allocation(k, {}, 0.0, "error", f"{type(e).__name__}: {e}"[:200])
        out.append(a)
    ilp = next((a for a in out if a.solver.startswith("ILP")), None)
    best = sum(next(t for t in tasks if t.case_id == c).value for c in ilp.assignments) if ilp else None
    try:
        bound = lp_bound(tasks, invs)
    except Exception:  # noqa: BLE001
        bound = None
    for a in out:
        a.metrics = evaluate(a, tasks, invs, cfg, best, bound)
    return out


# ---------------------------------------------------------------- lô MÔ PHỎNG (benchmark)
def synthetic_batch(n: int, n_inv: int, tightness: float, cfg: dict, seed: int = 0):
    """Lô hồ sơ & cán bộ MÔ PHỎNG — phân bố nguồn / ưu tiên / hạn là giả định để kiểm tra bộ giải, không phải số liệu ngân hàng.
    tightness = tổng giờ ước tính / tổng quỹ giờ (>1: thiếu người)."""
    rng = random.Random(seed)
    srcs = ["INTERNAL_DETECTION"] * 6 + ["BRANCH_REFERRAL"] * 2 + ["EXTERNAL_REQUEST", "MANUAL_REFERRAL"]
    pris = ["Khẩn"] + ["Cao"] * 3 + ["Trung bình"] * 4 + ["Thấp"] * 2
    tasks = []
    for i in range(n):
        s = rng.choice(srcs)
        acc = 1 + int(rng.expovariate(1 / 2.0))
        tasks.append(enrich(CaseTask(
            case_id=f"SIM-{i:04d}", priority=rng.choice(pris), source_type=s, received_at=f"2026-11-{1 + i * 27 // max(n, 1):02d}T{i % 24:02d}:00",
            n_accounts=acc, n_transactions=int(acc * rng.uniform(1, 6)), n_alerts=rng.randint(0, 4) if s == "INTERNAL_DETECTION" else 0,
            has_network=rng.random() < 0.3, days_left=rng.choice([None, 0, 1, 2, 3, 5, 8, 12]) if s != "MANUAL_REFERRAL" else None),
            cfg))
    total = sum(t.hours for t in tasks)
    cap = total / tightness / n_inv
    invs = [Investigator(f"inv{j}", f"Cán bộ MP {j}", round(cap * rng.uniform(0.8, 1.2), 1)) for j in range(n_inv)]
    return tasks, invs
