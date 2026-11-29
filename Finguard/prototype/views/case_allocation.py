import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases as C
import ui
from src.qape.case_allocation import Investigator, load_config, run_all, synthetic_batch

svc, user = C.service(), C.current_user()
role = svc.role(user)
qcfg = load_config()
ui.header("Phân bổ hồ sơ (QAPE)",
          "Đề xuất giao hồ sơ chưa phân công cho cán bộ điều tra theo ưu tiên rủi ro, giờ ước tính, độ phức tạp, hạn xử lý và "
          "quỹ giờ của từng người. Sáu phương pháp so sánh trên cùng dữ liệu; lãnh đạo chọn và bấm phân công — hệ thống "
          "không tự giao việc.", kicker="QAPE · Resource Optimization")

if role not in ("approver", "reviewer", "admin"):
    st.warning("Trang dành cho Lãnh đạo PCRT / Cán bộ rà soát (xem). Đổi người dùng ở thanh bên.")
    st.stop()

with st.expander("Bài toán & tham số (config/fa2_qape_cases.yaml — GIẢ ĐỊNH, cần hiệu chỉnh khi triển khai)"):
    st.latex(r"\max \sum_{c}\sum_{k} r_c\,u_c\,x_{ck}\quad\text{s.t.}\ \sum_k x_{ck}\le 1,\ \ \sum_c h_c\,x_{ck}\le R_k,\ \ "
             r"\sum_k x_{ck}=1\ \ \forall c\ \text{bắt buộc}")
    st.markdown(
        f"- **r_c** — điểm ưu tiên theo mức: {', '.join(f'{k} {v}' for k, v in qcfg['priority_score'].items())}.\n"
        f"- **u_c** — khẩn cấp theo hạn: 1 + {qcfg['urgency']['max_boost']}·(gần hạn trong {qcfg['urgency']['horizon_days']} "
        f"ngày làm việc); quá hạn {qcfg['urgency']['overdue']}.\n"
        "- **h_c** — giờ ước tính = (giờ cơ bản theo nguồn + theo số tài khoản / giao dịch / cảnh báo) × hệ số phức tạp.\n"
        f"- **R_k** — quỹ giờ kỳ {qcfg['capacity']['period_days']} ngày × {qcfg['capacity']['hours_per_day']} giờ, trừ "
        f"{int(100 * qcfg['capacity']['in_progress_factor'])}% giờ của hồ sơ đang xử lý.\n"
        f"- **Bắt buộc** — mức {', '.join(qcfg['mandatory']['priorities'])} hoặc còn ≤ {qcfg['mandatory']['due_within_days']} "
        "ngày làm việc tới hạn.\n"
        "- QUBO-SA và QAOA dùng lại mô-đun QAPE cũ (src/qape/qubo.py): chọn hồ sơ trên QUBO với tổng quỹ giờ rồi xếp best-fit. "
        "QAOA chỉ chạy lô ≤ 6 hồ sơ trên mô phỏng — thử nghiệm, không khẳng định lợi thế lượng tử.")

src = st.radio("Dữ liệu", ["Hàng đợi thật trong CSDL hồ sơ", "Lô MÔ PHỎNG (kiểm tra bộ giải ở quy mô lớn)"], horizontal=True)
if src.startswith("Hàng đợi"):
    tasks, invs, busy = C.allocation_inputs(svc, qcfg)
    if not tasks:
        st.info("Không có hồ sơ chưa phân công (Mới / Đánh giá ban đầu). Tạo hồ sơ ở **Tiếp nhận hồ sơ** hoặc dùng lô mô phỏng.")
        st.stop()
    st.markdown("**Quỹ giờ cán bộ** (sửa được để thử kịch bản)")
    cap = st.data_editor(pd.DataFrame([{"Mã": i.user_id, "Cán bộ": i.name, "Quỹ giờ còn lại": i.capacity,
                                        "Đang xử lý (hồ sơ)": sum(c["assignee_id"] == i.user_id for c, _ in busy)} for i in invs]),
                         disabled=["Mã", "Cán bộ", "Đang xử lý (hồ sơ)"], hide_index=True, use_container_width=True, key="cap_ed")
    invs = [Investigator(r["Mã"], r["Cán bộ"], float(r["Quỹ giờ còn lại"])) for r in cap.to_dict("records")]
else:
    c1, c2, c3, c4 = st.columns(4)
    n = c1.select_slider("Số hồ sơ", [6, 20, 50, 100, 200], value=50)
    k = c2.slider("Số cán bộ", 2, 12, 5)
    tight = c3.slider("Tổng giờ / tổng quỹ giờ", 0.8, 2.0, 1.4, 0.1)
    seed = c4.number_input("Seed", 0, 999, 1)
    tasks, invs = synthetic_batch(n, k, tight, qcfg, seed=int(seed))
    st.caption("⚠ Lô MÔ PHỎNG: nguồn, mức ưu tiên, hạn, số tài khoản là ngẫu nhiên theo giả định — chỉ để so sánh bộ giải.")

q = pd.DataFrame([{"Hồ sơ": t.case_id, "Ưu tiên": t.priority, "Nguồn": t.source_type, "TK": t.n_accounts, "GD": t.n_transactions,
                   "Còn (ngày LV)": t.days_left, "Phức tạp": t.complexity, "Giờ ước tính": t.hours, "Khẩn cấp u": t.urgency,
                   "Bắt buộc": "✔" if t.mandatory else "", "Giá trị r·u": round(t.value, 1)} for t in tasks])
st.markdown(f"**Hàng đợi** — {len(tasks)} hồ sơ · {q['Giờ ước tính'].sum():.1f} giờ ước tính · quỹ {sum(i.capacity for i in invs):.1f} giờ "
            f"· {int((q['Bắt buộc'] == '✔').sum())} bắt buộc")
st.dataframe(q, hide_index=True, use_container_width=True, height=min(38 + 35 * len(q), 300))

which = st.multiselect("Phương pháp", ["fifo", "priority", "greedy", "ilp", "qubo_sa", "qaoa"],
                       default=["fifo", "priority", "greedy", "ilp", "qubo_sa"] + (["qaoa"] if len(tasks) <= 6 else []),
                       format_func={"fifo": "FIFO / FCFS", "priority": "Ưu tiên (heuristic)", "greedy": "Greedy", "ilp": "ILP",
                                    "qubo_sa": "QUBO-SA", "qaoa": "QAOA (thử nghiệm)"}.get)
if st.button("▶ Chạy so sánh", type="primary") or "alloc" not in st.session_state:
    if "ilp" not in which:
        which = which + ["ilp"]
    with st.spinner("Đang giải…"):
        st.session_state["alloc"] = (src, [t.case_id for t in tasks], run_all(tasks, invs, qcfg, which=which))
res_src, res_ids, results = st.session_state["alloc"]
if res_src != src or res_ids != [t.case_id for t in tasks]:
    st.info("Dữ liệu đã đổi — bấm **Chạy so sánh** để tính lại.")
    st.stop()

tab = pd.DataFrame([{
    "Phương pháp": a.solver, "Trạng thái": a.status, "Hồ sơ được giao": a.metrics["cases_processed"],
    "Rủi ro cao được giao": f"{a.metrics['high_risk_prioritized']}/{a.metrics['high_risk_total']}",
    "Bắt buộc": f"{a.metrics['mandatory_assigned']}/{a.metrics['mandatory_total']}",
    "Giờ giao": a.metrics["workload_hours"], "Tải": f"{100 * a.metrics['utilization']:.0f}%",
    "Thỏa ràng buộc": "✅" if a.metrics["constraints_satisfied"] else "❌",
    "So với ILP": a.metrics["quality_vs_ilp"], "So với cận LP": a.metrics["quality_vs_lp_bound"],
    "Thời gian (s)": a.metrics["runtime_s"], "Ghi chú": a.note} for a in results])
st.dataframe(tab, hide_index=True, use_container_width=True)
st.caption("«So với cận LP» = giá trị / cận trên của bài toán nới lỏng tuyến tính — đo độ tối ưu kể cả khi ILP dừng ở giới hạn "
           "thời gian. FIFO giao theo thứ tự đến nên có thể bỏ sót hồ sơ bắt buộc.")

fig = go.Figure(go.Bar(x=[a.solver for a in results], y=[a.metrics["objective"] for a in results],
                       marker_color=["#c0392b" if not a.metrics["constraints_satisfied"] else "#2e86c1" for a in results]))
fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Tổng giá trị ưu tiên × khẩn cấp được xử lý",
                  yaxis_title="Σ r·u")
st.plotly_chart(fig, use_container_width=True)

ok = [a for a in results if a.assignments]
pick = st.selectbox("Xem phương án", [a.solver for a in ok], index=next((i for i, a in enumerate(ok) if a.solver.startswith("ILP")), 0))
plan = next(a for a in ok if a.solver == pick)
T = {t.case_id: t for t in tasks}
names = {i.user_id: i.name for i in invs}
d = pd.DataFrame([{"Hồ sơ": c, "Giao cho": names[k], "Mã cán bộ": k, "Ưu tiên": T[c].priority, "Giờ": T[c].hours,
                   "Bắt buộc": "✔" if T[c].mandatory else ""} for c, k in sorted(plan.assignments.items())])
deferred = [t.case_id for t in tasks if t.case_id not in plan.assignments]
st.dataframe(d, hide_index=True, use_container_width=True)
load = d.groupby("Giao cho")["Giờ"].sum() if len(d) else pd.Series(dtype=float)
st.caption("Tải theo cán bộ: " + " · ".join(f"{n}: {load.get(n, 0):.1f}/{i.capacity:.1f} giờ" for i in invs for n in [i.name])
           + (f" · Hoãn sang kỳ sau: {', '.join(deferred)}" if deferred else ""))

if src.startswith("Hàng đợi"):
    if role != "approver":
        st.caption("Chỉ Lãnh đạo PCRT áp dụng được phân công.")
    else:
        with st.form("apply_alloc"):
            st.markdown(f"**Áp dụng phương án {pick}** — hệ thống thực hiện «Bắt đầu đánh giá ban đầu» (nếu hồ sơ đang Mới) và "
                        "«Phân công» thay mặt bạn, ghi nhật ký với tên bạn và lý do dưới đây.")
            chosen = st.multiselect("Hồ sơ áp dụng", list(plan.assignments), default=list(plan.assignments))
            reason = st.text_input("Lý do", value=f"Theo đề xuất QAPE ({pick}), đã xem xét")
            if st.form_submit_button("Phân công", type="primary"):
                done, errs = [], []
                for c in chosen:
                    try:
                        if svc.get_case(c)["status"] == "NEW":
                            svc.act(user, c, "start_assessment")
                        svc.act(user, c, "assign", assignee=plan.assignments[c], reason=reason)
                        done.append(c)
                    except Exception as e:  # noqa: BLE001
                        errs.append(f"{c}: {e}")
                st.session_state.pop("alloc", None)
                if done:
                    st.success(f"Đã phân công {len(done)} hồ sơ: {', '.join(done)}.")
                for e in errs:
                    st.error(e)
