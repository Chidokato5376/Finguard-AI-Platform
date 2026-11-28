import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases as C
import core
import inference as inf
import ui

ui.header("Hồ sơ vụ việc",
          "Nơi cán bộ và lãnh đạo PCRT xử lý hồ sơ từ cả bốn luồng: xem bằng chứng do FinGuard tổng hợp, ghi kết quả "
          "điều tra, kết luận, phê duyệt theo nguyên tắc 4 mắt và lưu nhật ký từng thao tác.",
          kicker="Anti-Money Laundering Operations")

store = C.get_store()
user = st.session_state.get("user", "Cán bộ PCRT 01")
role = C.USERS.get(user)
if msg := st.session_state.pop("case_flash", None):
    st.success(msg)

# ---------------------------------------------------------------- Danh sách hồ sơ
items = list(store["items"].values())
f1, f2, f3 = st.columns([2.2, 1, 1])
flows = f1.multiselect("Luồng", list(C.FLOWS), default=st.session_state.pop("case_filter_flow", list(C.FLOWS)),
                       format_func=lambda k: f"{C.FLOWS[k]['icon']} Luồng {k[1]} · {C.FLOWS[k]['name']}")
mine_only = f2.toggle("Chỉ việc của tôi", value=False, help=f"Hồ sơ đang chờ {user} xử lý.")
show_closed = f3.toggle("Hiện hồ sơ đã đóng", value=False)

rows = [c for c in items if c["flow"] in flows and (show_closed or C.is_open(c))
        and (not mine_only or C.can_act(c, user)[0])]
rows.sort(key=lambda c: (not C.is_open(c), C.PRIORITIES.index(c["priority"]), c["due"] or pd.Timestamp.max.date()))
my_count = sum(C.can_act(c, user)[0] for c in items)
st.caption(f"Đăng nhập: **{user}** ({C.ROLES[role]}) · {my_count} hồ sơ đang chờ bạn xử lý. Đổi vai trò ở thanh bên.")
if not rows:
    st.info("Không có hồ sơ nào khớp bộ lọc. Tạo hồ sơ mới ở trang **Tiếp nhận hồ sơ**.")
    st.stop()


def due_text(c: dict) -> str:
    left = C.days_left(c)
    if left is None or not C.is_open(c):
        return "—"
    return "Quá hạn" if left < 0 else ("Hôm nay" if left == 0 else f"{left} ngày LV")


table = pd.DataFrame({
    "Mã hồ sơ": [c["id"] for c in rows],
    "Luồng": [f"{C.FLOWS[c['flow']]['icon']} L{c['flow'][1]}" for c in rows],
    "Tiêu đề": [c["title"] + (" · MINH HỌA" if c["demo"] else "") for c in rows],
    "Bước hiện tại": [C.status_text(c) for c in rows],
    "Người xử lý": [c["assignee"] or "—" for c in rows],
    "Ưu tiên": [c["priority"] for c in rows],
    "Hạn": [f"{c['due']:%d/%m/%Y}" if c["due"] else "—" for c in rows],
    "Còn lại": [due_text(c) for c in rows],
    "Việc của tôi": ["●" if C.can_act(c, user)[0] else "" for c in rows],
})
ev_sel = st.dataframe(table, hide_index=True, use_container_width=True, height=min(38 + 35 * len(rows), 300),
                      on_select="rerun", selection_mode="single-row", key=f"case_table_{st.session_state.get('case_table_v', 0)}")
picked = ev_sel.selection.rows if ev_sel and hasattr(ev_sel, "selection") else []
ids = [c["id"] for c in rows]
if picked:
    st.session_state["open_case"] = ids[picked[0]]
cid = st.session_state.get("open_case")
case = store["items"][cid] if cid in ids else rows[0]

# ---------------------------------------------------------------- Chi tiết hồ sơ
flow = C.FLOWS[case["flow"]]
ev = C.evidence(case)
st.divider()
tag = '<span class="fg-tag">MINH HỌA</span>' if case["demo"] else ""
st.markdown(f'<div class="fg-kicker">{flow["icon"]} Luồng {case["flow"][1]} · {flow["name"]}</div>'
            f'<h3 style="margin-top:.1rem">{case["id"]} · {case["title"]}{tag}</h3>', unsafe_allow_html=True)
st.markdown(ui.flow_html(C.ui_steps(case["flow"]), states=C.step_states(case), show_ai=False),
            unsafe_allow_html=True)

left, right = st.columns([2.3, 1])
with left:
    tabs = st.tabs(["Tổng quan rủi ro", "Giao dịch liên quan", "Mạng lưới", "Giải thích AI", "Dự thảo báo cáo",
                    "Nhật ký"])
    with tabs[0]:
        m = st.columns(5)
        m[0].metric("Tài khoản", len(ev["accounts"]))
        m[1].metric("GD liên quan", core.fmt_num(len(ev["related"])))
        m[2].metric("GD bị cảnh báo", ev["alerts"])
        m[3].metric("GD 🔴", ev["critical"])
        m[4].metric("Mức cao nhất", "—" if ev["max_level"] is None else
                    f"{core.LEVELS[ev['max_level']][0]} {core.LEVELS[ev['max_level']][1]}",
                    help=f"Điểm hệ thống cao nhất trong các giao dịch liên quan: {core.dec(ev['max_score'], 3)}/100.")
        if ev["missing"]:
            st.warning("Không thấy trong dữ liệu đã chấm điểm: " + ", ".join(ev["missing"]))
        a, b = st.columns([1, 1.2])
        with a:
            st.markdown("**Nguồn hồ sơ**")
            src = {"Ngày tạo": f"{case['created']:%H:%M %d/%m/%Y}", "Ưu tiên": case["priority"], **case["source"]}
            st.dataframe(pd.DataFrame({"Mục": list(src), "Nội dung": [str(v) for v in src.values()]}),
                         hide_index=True, use_container_width=True)
        with b:
            st.markdown("**Dấu hiệu đáng ngờ FinGuard phát hiện**")
            flags = C.red_flags(ev)
            st.markdown("\n".join(f"- {t}" for t in flags) if flags else "Không có dấu hiệu nổi bật trong dữ liệu.")
            st.caption(f"Gợi ý ưu tiên theo dữ liệu: **{C.suggested_priority(ev)}**")
        if len(ev["clusters"]):
            st.markdown("**Cụm mạng lưới có liên quan**")
            cl = ev["clusters"].drop(columns=["members", "label_share"]).copy()
            cl.columns = ["Cụm", "Tài khoản", "GD cảnh báo", "Tổng tiền", "Điểm cao nhất", "Số 🔴"]
            st.dataframe(cl, hide_index=True, use_container_width=True)
        if st.toggle("Hiện nhãn thật AMLWorld (chỉ để kiểm chứng demo)", key=f"truth_{case['id']}"):
            rel = ev["related"]
            st.caption(f"{int(rel['label'].astype(bool).sum())}/{len(rel)} giao dịch liên quan có nhãn rửa tiền; "
                       f"trong các GD bị cảnh báo: {int(rel.loc[rel['level'] != 'low', 'label'].astype(bool).sum())}"
                       f"/{ev['alerts']}.")
    with tabs[1]:
        rel = ev["related"].sort_values("score_he_thong", ascending=False)
        st.dataframe(pd.DataFrame({
            "Thời điểm": rel["timestamp"].dt.strftime("%d/%m/%Y %H:%M"), "Từ": rel["account_id"],
            "Đến": rel["counterparty_id"], "Số tiền": rel["amount"].round(2), "Tiền tệ": rel["currency"].astype(str),
            "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in rel["level"]],
            "Điểm": (100 * rel["score_he_thong"]).round(3)}), hide_index=True, use_container_width=True, height=360)
        st.caption("Giao dịch của các tài khoản trong hồ sơ: khung mẫu 3 giờ + ngữ cảnh ±24 giờ quanh các cảnh báo cao "
                   "nhất. Điểm là điểm thật của hệ thống (95% GBDT + 5% DRRE).")
    with tabs[2]:
        sub = ev["related"].sort_values("score_he_thong", ascending=False).head(160)
        g = nx.DiGraph()
        g.add_edges_from(zip(sub["account_id"], sub["counterparty_id"]))
        if g.number_of_nodes():
            pos = nx.spring_layout(g.to_undirected(), seed=3, k=1.6 / max(g.number_of_nodes(), 1) ** 0.5)
            fig = go.Figure()
            for lvl, color, width in (("low", "#2B4763", 1), ("medium", ui.AMBER, 1.8), ("critical", ui.RED, 2.4)):
                part = sub[sub["level"] == lvl]
                xs, ys = [], []
                for r in part.itertuples():
                    xs += [pos[r.account_id][0], pos[r.counterparty_id][0], None]
                    ys += [pos[r.account_id][1], pos[r.counterparty_id][1], None]
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width),
                                         hoverinfo="skip", name={"low": "Bình thường", "medium": "Cần xác minh",
                                                                 "critical": "Chặn ngay"}[lvl]))
            inside = set(ev["accounts"])
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in g.nodes], y=[pos[n][1] for n in g.nodes], mode="markers", name="Tài khoản",
                marker=dict(size=[16 if n in inside else 8 for n in g.nodes],
                            color=[ui.RED if n in inside else ui.CYAN for n in g.nodes],
                            line=dict(width=[3 if n in inside else 0 for n in g.nodes], color="#F4FAFF")),
                text=list(g.nodes), hoverinfo="text"))
            fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))
            st.plotly_chart(ui.style(fig, 430), use_container_width=True)
            st.caption("Nút đỏ viền trắng: tài khoản trong hồ sơ. Xem sâu hơn ở trang Fraud Network Intelligence.")
        else:
            st.info("Không có giao dịch nào của các tài khoản này trong dữ liệu demo.")
    with tabs[3]:
        top = ev["top"]
        if top is None or not inf.shap_available():
            st.info("Không có giao dịch có đặc trưng đầy đủ để giải thích.")
        else:
            x = core.sample().iloc[[int(top["tx_id"])]]
            base, sv = inf.shap_values(x)
            feats = core.features()
            order = np.argsort(-np.abs(sv[0]))[:10][::-1]
            st.markdown(f"Giao dịch rủi ro nhất của hồ sơ: **TX-{int(top['tx_id']):06d}** · {top['account_id']} → "
                        f"{top['counterparty_id']} · {top['amount']:,.2f} {top['currency']} · mức "
                        f"{core.LEVELS[top['level']][0]} {core.LEVELS[top['level']][1]} · xác suất ước tính "
                        f"{core.fmt_pct(float(core.probability(np.array([top['score_he_thong']]))[0]), 1)}")
            fig = go.Figure(go.Bar(
                x=sv[0][order], orientation="h",
                y=[inf.factor_text(feats[j], float(x.iloc[0][feats[j]]), float(sv[0][j])) for j in order],
                marker_color=[ui.RED if v > 0 else ui.GREEN for v in sv[0][order]]))
            st.plotly_chart(ui.style(fig, 380, legend=False), use_container_width=True)
            st.caption("SHAP TreeExplainer trên mô hình GBDT 28 đặc trưng: thanh đỏ đẩy rủi ro lên, thanh xanh kéo "
                       "xuống (đơn vị log-odds).")
    with tabs[4]:
        draft = C.str_draft(case, ev)
        st.download_button("Tải dự thảo (.md)", draft, file_name=f"{case['id']}_du_thao.md", mime="text/markdown")
        with st.container(border=True, height=420):
            st.markdown(draft)
    with tabs[5]:
        st.dataframe(pd.DataFrame([{
            "Thời điểm": f"{e['time']:%H:%M:%S %d/%m}", "Người thực hiện": e["actor"], "Vai trò": e["role"],
            "Bước": e["stage"], "Thao tác": e["action"], "Ghi chú": e["note"]} for e in case["events"]]),
            hide_index=True, use_container_width=True)
        st.caption("Nhật ký chỉ ghi thêm, không sửa / xóa — phục vụ kiểm toán nội bộ và thanh tra.")

# ---------------------------------------------------------------- Bảng thao tác
with right:
    with st.container(border=True):
        cur = C.stage(case)
        st.markdown(f"**Bước hiện tại:** {cur['name']}")
        st.markdown(f'<span class="fg-lane {cur["role"]}">{C.ROLES[cur["role"]]}</span>'
                    + (f" · xử lý: **{case['assignee']}**" if case["assignee"] else ""), unsafe_allow_html=True)
        if case["due"] and C.is_open(case):
            left_days = C.days_left(case)
            text = f"Hạn {case['due']:%d/%m/%Y} · {due_text(case)}"
            (st.error if left_days < 0 else st.warning if left_days <= 1 else st.caption)(text)
        if case["decision"]:
            st.markdown(f"Kết luận: **{case['decision']}**")
        if case["submitted_ref"]:
            st.caption(f"Mã gửi (mô phỏng): {case['submitted_ref']}")

        ok, why = C.can_act(case, user)
        k = case["id"]

        def do(action: str, note: str = "", assignee: str | None = None, prio: str | None = None) -> None:
            if prio:
                case["priority"] = prio
            C.apply(case, action, user, note, assignee=assignee)
            st.session_state["case_flash"] = f"{case['id']}: {action} — đã chuyển sang «{C.status_text(case)}»."
            C.focus(case["id"])
            st.rerun()

        if not C.is_open(case):
            st.success("Hồ sơ đã đóng và lưu trữ.")
        elif not ok:
            st.info(why)
        else:
            kind = cur["kind"]
            if kind == "assign":
                load = {o: sum(1 for c in items if C.is_open(c) and c["assignee"] == o) for o in C.OFFICERS}
                best = min(load, key=load.get)
                who = st.selectbox("Giao cho", C.OFFICERS, index=C.OFFICERS.index(best), key=f"as_{k}",
                                   format_func=lambda o: f"{o} · đang giữ {load[o]} hồ sơ")
                prio = st.selectbox("Mức ưu tiên", C.PRIORITIES, key=f"pr_{k}",
                                    index=C.PRIORITIES.index(C.suggested_priority(ev)))
                note = st.text_input("Ghi chú", key=f"n_{k}")
                if st.button("Phân công", type="primary", use_container_width=True):
                    do("Phân công", note, assignee=who, prio=prio)
            elif kind == "review":
                note = st.text_area("Nhận định ban đầu", key=f"n_{k}", height=90)
                if st.button("Nâng cấp thành hồ sơ điều tra", type="primary", use_container_width=True):
                    do("Nâng cấp thành hồ sơ điều tra", note)
                if st.button("Đóng — báo động giả", use_container_width=True):
                    if not note.strip():
                        st.error("Cần ghi lý do đóng báo động giả.")
                    else:
                        do("Đóng — báo động giả", note)
                st.caption("Kết luận báo động giả được lưu thành nhãn phản hồi để hiệu chỉnh mô hình.")
            elif kind == "investigate":
                note = st.text_area("Kết quả điều tra / rà soát", key=f"n_{k}", height=150,
                                    placeholder="Đối chiếu KYC, mục đích giao dịch, quan hệ giữa các tài khoản…")
                if st.button("Hoàn tất điều tra", type="primary", use_container_width=True):
                    if not note.strip():
                        st.error("Cần nhập kết quả điều tra.")
                    else:
                        do("Hoàn tất điều tra", note)
            elif kind == "conclude":
                dec = st.radio("Kết luận", flow["decisions"], key=f"d_{k}")
                note = st.text_area("Căn cứ kết luận", key=f"n_{k}", height=90)
                if st.button("Trình lãnh đạo phê duyệt", type="primary", use_container_width=True):
                    do(dec, note)
            elif kind == "approve":
                st.markdown(f"Đề xuất của **{case['concluded_by']}**: {case['decision']}")
                if case["findings"]:
                    st.caption(case["findings"])
                note = st.text_area("Ý kiến phê duyệt", key=f"n_{k}", height=80)
                if st.button("Phê duyệt", type="primary", use_container_width=True):
                    do("Phê duyệt", note)
                if st.button("Trả lại để bổ sung", use_container_width=True):
                    if not note.strip():
                        st.error("Cần ghi nội dung yêu cầu bổ sung.")
                    else:
                        do("Trả lại để bổ sung", note)
            elif kind == "submit":
                st.caption("Bản demo **mô phỏng** bước gửi: chưa kết nối hệ thống báo cáo của NHNN hay cơ quan yêu cầu. "
                           "Tải dự thảo ở tab «Dự thảo báo cáo».")
                note = st.text_input("Số / kênh gửi", key=f"n_{k}")
                if st.button(C.SUBMIT_LABEL[case["flow"]], type="primary", use_container_width=True):
                    do(C.SUBMIT_LABEL[case["flow"]], note)

    if st.button("🕵️ Mở trong Investigation Workspace", use_container_width=True):
        st.session_state["inv_focus"] = {"kind": "case", "id": case["id"]}
        st.switch_page("views/investigation.py")
    if case.get("notes"):
        st.caption(f"📝 {len(case['notes'])} ghi chú điều tra · {len(C.pending_verifications(case))} mục chờ xác minh")
    with st.expander("Thêm ghi chú vào hồ sơ"):
        extra = st.text_area("Ghi chú", key=f"x_{case['id']}", label_visibility="collapsed")
        if st.button("Lưu ghi chú", disabled=not extra.strip()):
            C.add_note(case, user, extra)
            C.focus(case["id"])
            st.rerun()
    st.caption("Mọi thao tác đều ghi vào Nhật ký kèm người thực hiện và thời điểm.")
