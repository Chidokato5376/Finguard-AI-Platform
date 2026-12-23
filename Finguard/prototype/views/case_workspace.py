import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases as C
import core
import forecast as fc
import forecast_ui
import str_ui
import inference as inf
import ui

svc, user = C.service(), C.current_user()
cfg = svc.cfg
role = svc.role(user)
ui.header("Hồ sơ vụ việc",
          "Hồ sơ lưu trong cơ sở dữ liệu (SQLite). Thanh thao tác chỉ hiện hành động mà vai trò của bạn được làm ở trạng "
          "thái hiện tại — và tầng xử lý kiểm lại lần nữa. Mọi thay đổi ghi nhật ký có giá trị trước / sau.",
          kicker="AML Case Management")
if msg := st.session_state.pop("case_flash", None):
    st.success(msg)

# ---------------------------------------------------------------- danh sách
f1, f2, f3, f4 = st.container(border=True).columns([1.6, 1.6, .8, .9], vertical_alignment="bottom")
srcs = f1.multiselect("Nguồn", list(cfg["sources"]), placeholder="Tất cả",
                      format_func=lambda k: cfg["sources"][k]["label"].split(" (")[0]) or list(cfg["sources"])
stats = f2.multiselect("Trạng thái", list(cfg["statuses"]), placeholder="Tất cả hồ sơ đang mở",
                       format_func=lambda s: cfg["statuses"][s][0]) or [s for s in cfg["statuses"] if s not in svc.terminal]
mine_only = f3.toggle("Chỉ việc của tôi", value=False)
show_closed = f4.toggle("Gồm hồ sơ đã đóng", value=False)
rows = [c for c in svc.list_cases(user, include_closed=show_closed) if c["source_type"] in srcs and c["status"] in
        (stats + (list(svc.terminal) if show_closed else []))]
if mine_only:
    rows = [c for c in rows if svc.available_actions(user, c["case_id"])]
st.caption(f"Đăng nhập: **{C.user_label(svc, user)}** ({cfg['roles'][role]}) · thấy {len(rows)} hồ sơ"
           + (" · cán bộ điều tra chỉ thấy hồ sơ được giao hoặc do mình tạo" if role == "investigator" else ""))
if not rows:
    st.info("Không có hồ sơ nào khớp bộ lọc hoặc bạn không có quyền xem. Tạo hồ sơ ở trang **Tiếp nhận hồ sơ**.")
    st.stop()


def due_text(c: dict) -> str:
    left = C.days_left(c)
    if left is None or c["status"] in svc.terminal:
        return "—"
    return "Quá hạn" if left < 0 else ("Hôm nay" if left == 0 else f"{left} ngày LV")


table = pd.DataFrame({
    "Mã hồ sơ": [c["case_id"] for c in rows], "Nguồn": [cfg["sources"][c["source_type"]]["label"].split(" (")[0] for c in rows],
    "Tiêu đề": [c["title"] + (" · MINH HỌA" if c["is_demo"] else "") for c in rows],
    "Trạng thái": [c["status_label"] for c in rows], "Cán bộ điều tra": [C.user_label(svc, c["assignee_id"]) for c in rows],
    "Ưu tiên": [c["priority"] for c in rows], "Hạn": [c["due_date"] or "—" for c in rows],
    "Còn lại": [due_text(c) for c in rows],
    "Việc của tôi": ["●" if svc.available_actions(user, c["case_id"]) else "" for c in rows]})
ev_sel = st.dataframe(table.style.apply(ui.level_text, subset=["Ưu tiên", "Trạng thái", "Còn lại"]), hide_index=True, use_container_width=True, height=min(38 + 35 * len(rows), 300),
                      on_select="rerun", selection_mode="single-row", key=f"case_table_{st.session_state.get('case_table_v', 0)}")
ids = [c["case_id"] for c in rows]
picked = ev_sel.selection.rows if ev_sel and hasattr(ev_sel, "selection") else []
if picked:
    st.session_state["open_case"] = ids[picked[0]]
cid = st.session_state.get("open_case") if st.session_state.get("open_case") in ids else ids[0]
case = svc.get_case(cid, user=user)
ev = C.evidence(case)

# ---------------------------------------------------------------- chi tiết
st.divider()
tag = '<span class="fg-tag">MINH HỌA</span>' if case["is_demo"] else ""
st.markdown(f'<div class="fg-kicker">{cfg["sources"][case["source_type"]]["label"]}'
            f'</div><h3 style="margin-top:.1rem">{case["case_id"]} · {case["title"]}{tag}</h3>', unsafe_allow_html=True)
path = C.LIFECYCLE
cur = C.SIDE.get(case["status"], case["status"])
visited = {h["to_status"] for h in case["history"]}
states = ["cur" if s == cur else ("done" if s in visited else "") for s in path]
st.markdown(ui.flow_html([{"name": cfg["statuses"][s][0], "role": "system", "role_name": "", "ai": ""} for s in path],
                         states=states, show_ai=False), unsafe_allow_html=True)
if case["status"] in C.SIDE:
    st.warning(f"Trạng thái hiện tại: **{case['status_label']}**")
if case["merged_into"]:
    st.info(f"Hồ sơ đã được gộp vào **{case['merged_into']}**.")
if case["parent_case_id"]:
    st.caption(f"Tách từ hồ sơ {case['parent_case_id']}.")

left, right = st.columns([2.3, 1])
with left:
    tabs = st.tabs(["Tổng quan rủi ro", "Giao dịch", "Mạng lưới", "Giải thích AI", "Ghi chú & bằng chứng",
                    "Quyết định & phê duyệt", "Báo cáo STR", "Lịch sử & nhật ký"])
    with tabs[0]:
        ui.kpis([("Mức cao nhất", "—" if ev["max_level"] is None else core.LEVELS[ev["max_level"]][1], "Đề xuất của mô hình", ev["max_level"] or ""),
                 ("GD bị cảnh báo", ev["alerts"], f"Trong {core.fmt_num(len(ev['related']))} GD liên quan", "critical" if ev["alerts"] else ""),
                 ("GD gắn hồ sơ", len(case["tx_keys"]), "Căn cứ trực tiếp", "accent"),
                 ("Tài khoản", len(ev["accounts"]), "Thuộc hồ sơ", ""),
                 ("Bằng chứng", len(case["evidence"]), f"{len(case['notes'])} ghi chú", "")])
        if ev["missing"]:
            st.caption("Không có giao dịch trong khung cảnh báo của web: " + ", ".join(ev["missing"]))
        a, b = st.columns([1, 1.2])
        with a:
            st.markdown("**Tiếp nhận**")
            src = {"Mã tham chiếu": case["source_ref"] or "—", "Nhận lúc": case["received_at"][:16].replace("T", " "),
                   "Người tạo": C.user_label(svc, case["created_by"]), "Ưu tiên": case["priority"],
                   "Hạn xử lý": case["due_date"] or "—", **{k: str(v) for k, v in case["source_detail"].items()}}
            st.dataframe(pd.DataFrame({"Mục": list(src), "Nội dung": list(src.values())}), hide_index=True,
                         use_container_width=True)
            if case["description"]:
                st.caption(case["description"])
        with b:
            st.markdown("**Dấu hiệu FinGuard phát hiện**")
            flags = C.red_flags(ev)
            st.markdown("\n".join(f"- {t}" for t in flags) if flags else "Không có dấu hiệu nổi bật trong dữ liệu.")
            st.caption(f"Gợi ý ưu tiên theo dữ liệu: **{C.suggested_priority(ev)}**")
        if case["alerts"]:
            st.markdown("**Cảnh báo gắn với hồ sơ**")
            st.dataframe(pd.DataFrame(case["alerts"])[["alert_id", "tx_key", "level", "score", "model", "created_at"]],
                         hide_index=True, use_container_width=True)
    with tabs[1]:
        rel = ev["related"].sort_values("score_he_thong", ascending=False)
        st.dataframe(pd.DataFrame({
            "Thời điểm": rel["timestamp"].dt.strftime("%d/%m/%Y %H:%M"), "Từ": rel["account_id"], "Đến": rel["counterparty_id"],
            "Số tiền": rel["amount"].round(2), "Tiền tệ": rel["currency"].astype(str),
            "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in rel["level"]],
            "Điểm": (100 * rel["score_he_thong"]).round(3)}), hide_index=True, use_container_width=True, height=340)
        if case["tx_keys"]:
            st.caption("Giao dịch gắn trực tiếp với hồ sơ: " + " · ".join(case["tx_keys"][:10]))
    with tabs[2]:
        sub = ev["related"].sort_values("score_he_thong", ascending=False).head(160)
        g = nx.DiGraph()
        g.add_edges_from(zip(sub["account_id"], sub["counterparty_id"]))
        if g.number_of_nodes():
            pos = nx.spring_layout(g.to_undirected(), seed=3, k=1.6 / max(g.number_of_nodes(), 1) ** 0.5)
            fig = go.Figure()
            for lvl, color, width in (("low", "#5B7594", 1), ("medium", ui.AMBER, 1.8), ("critical", ui.RED, 2.4)):
                part = sub[sub["level"] == lvl]
                xs, ys = [], []
                for r in part.itertuples():
                    xs += [pos[r.account_id][0], pos[r.counterparty_id][0], None]
                    ys += [pos[r.account_id][1], pos[r.counterparty_id][1], None]
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width), hoverinfo="skip",
                                         name={"low": "Bình thường", "medium": "Cần xác minh", "critical": "Chặn ngay"}[lvl]))
            inside = set(ev["accounts"])
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in g.nodes], y=[pos[n][1] for n in g.nodes], mode="markers", name="Tài khoản",
                marker=dict(size=[16 if n in inside else 8 for n in g.nodes],
                            color=[ui.RED if n in inside else ui.CYAN for n in g.nodes]),
                text=list(g.nodes), hoverinfo="text"))
            hot = sub.assign(h=sub["level"] != "low").groupby(["account_id", "counterparty_id"], observed=True)["h"].any()
            ui.arrows(fig, hot.index, pos, [ui.RED if h else "#5B7594" for h in hot])
            fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))
            st.plotly_chart(ui.style(fig, 420), use_container_width=True)
            st.caption("Xem sâu (vai trò, truy vết, mở rộng): nút «Mở trong Investigation Workspace».")
        else:
            st.info("Không có giao dịch nào của các tài khoản này trong dữ liệu demo.")
        if fc.freeze_available() and ev["accounts"]:
            with st.expander("Nếu phong toả một tài khoản trong hồ sơ (mô phỏng)"):
                who = st.selectbox("Tài khoản", sorted(ev["accounts"]), key=f"frz_{cid}")
                forecast_ui.freeze_panel(who, f"case_{cid}", compact=True)
    with tabs[3]:
        top = ev["top"]
        if top is None or not inf.shap_available():
            st.info("Không có giao dịch có đặc trưng đầy đủ để giải thích.")
        else:
            x = core.sample().iloc[[int(top["tx_id"])]]
            base, sv = inf.shap_values(x)
            feats = core.features()
            order = np.argsort(-np.abs(sv[0]))[:10][::-1]
            st.markdown(f"Giao dịch rủi ro nhất: **TX-{int(top['tx_id']):06d}** · {top['account_id']} → {top['counterparty_id']} · "
                        f"{top['amount']:,.2f} {top['currency']} · {core.LEVELS[top['level']][0]} {core.LEVELS[top['level']][1]}")
            fig = go.Figure(go.Bar(x=sv[0][order], orientation="h",
                                   y=[inf.factor_text(feats[j], float(x.iloc[0][feats[j]]), float(sv[0][j])) for j in order],
                                   marker_color=[ui.RED if v > 0 else ui.GREEN for v in sv[0][order]]))
            st.plotly_chart(ui.style(fig, 380, legend=False), use_container_width=True)
            st.caption("SHAP trên GBDT M2s, 42 đặc trưng (log-odds). Căn cứ hỗ trợ, không phải kết luận.")
    with tabs[4]:
        notes = case["notes"]
        st.markdown(f"**{len(notes)} ghi chú · {len(case['evidence'])} tệp bằng chứng**")
        if notes:
            st.dataframe(pd.DataFrame([{
                "#": n["note_id"], "Lúc": n["created_at"][:16].replace("T", " "), "Người ghi": C.user_label(svc, n["author_id"]),
                "Loại": n["kind"], "Nội dung": n["text"], "Kết quả": n["outcome"] or "",
                "Xác minh": ("✅ " + C.user_label(svc, n["verified_by"])) if n["verified_by"] else ("⏳" if n["needs_verification"] else "")}
                for n in notes]), hide_index=True, use_container_width=True)
        for e_ in case["evidence"]:
            st.download_button(f"📎 {e_['name']} ({e_['size']:,} B · sha256 {e_['sha256'][:12]}…)",
                               svc.evidence_content(user, cid, e_["evidence_id"]), file_name=e_["name"],
                               key=f"ev_{cid}_{e_['evidence_id']}")
        with st.form(f"note_{cid}", clear_on_submit=True):
            a, b = st.columns([1.2, 2])
            kind = a.selectbox("Loại", ["Ghi chú", "Nhận định", "Bằng chứng đính kèm", "Cần xác minh", "Kết quả rà soát"])
            outcome = b.selectbox("Kết quả rà soát (nếu có)", ["—", "Nghi vấn có cơ sở", "Cần thêm thông tin",
                                                               "Không phát hiện bất thường", "Báo động giả"])
            text = st.text_area("Nội dung", height=80)
            upload = st.file_uploader("Đính kèm (≤ 5 MB)")
            if st.form_submit_button("Lưu"):
                try:
                    nid = svc.add_note(user, cid, text, kind=kind, outcome=None if outcome == "—" else outcome)
                    if upload is not None:
                        data = upload.getvalue()
                        if len(data) > 5 * 1024 * 1024:
                            raise C.WorkflowError("Tệp vượt 5 MB.")
                        svc.add_evidence(user, cid, upload.name, data, note_id=nid)
                    st.session_state["case_flash"] = "Đã lưu ghi chú."
                    st.rerun()
                except (C.PermissionDenied, C.WorkflowError) as exc:
                    st.error(str(exc))
        pending = [n for n in notes if n["needs_verification"] and not n["verified_by"]]
        if pending:
            with st.form(f"verify_{cid}"):
                nid = st.selectbox("Mục chờ xác minh", [n["note_id"] for n in pending],
                                   format_func=lambda i: f"#{i} · {next(n['text'] for n in pending if n['note_id'] == i)[:70]}")
                res = st.text_input("Kết quả xác minh")
                if st.form_submit_button("Đánh dấu đã xác minh"):
                    try:
                        svc.verify_note(user, cid, nid, res)
                        st.rerun()
                    except (C.PermissionDenied, C.WorkflowError) as exc:
                        st.error(str(exc))
    with tabs[5]:
        st.markdown("**Kết luận**: " + (cfg["conclusions"].get(case["conclusion"]) or "chưa có"))
        if case["findings"]:
            st.caption(case["findings"])
        for title, data, cols in (
                ("Quyết định (điều tra / rà soát)", case["decisions"], {"stage": "Cấp", "decided_by": "Người", "decision": "Quyết định",
                                                                         "rationale": "Căn cứ", "created_at": "Lúc"}),
                ("Bản ghi phê duyệt", case["approvals"], {"approver_id": "Người phê duyệt", "decision": "Quyết định",
                                                         "reason": "Lý do", "created_at": "Lúc"}),
                ("Phân công", case["assignments"], {"assignee_id": "Cán bộ", "assigned_by": "Người giao", "assigned_at": "Từ",
                                                    "ended_at": "Đến", "reason": "Lý do"})):
            st.markdown(f"**{title}**")
            if data:
                d = pd.DataFrame(data)[list(cols)].rename(columns=cols)
                for col in d.columns:
                    if col in ("Người", "Người phê duyệt", "Cán bộ", "Người giao"):
                        d[col] = d[col].map(lambda u: C.user_label(svc, u))
                st.dataframe(d, hide_index=True, use_container_width=True)
            else:
                st.caption("Chưa có.")
    with tabs[6]:
        str_ui.render(cid, key=f"str_{cid}")
    with tabs[7]:
        st.markdown("**Lịch sử trạng thái**")
        st.dataframe(pd.DataFrame([{
            "Lúc": h["created_at"][:19].replace("T", " "), "Từ": cfg["statuses"].get(h["from_status"], ["—"])[0],
            "Sang": cfg["statuses"][h["to_status"]][0], "Hành động": cfg["labels"].get(h["action"], h["action"]),
            "Người": C.user_label(svc, h["actor_id"]), "Lý do": h["reason"] or ""} for h in case["history"]]),
            hide_index=True, use_container_width=True)
        st.markdown("**Nhật ký kiểm toán** (giá trị trước → sau)")
        st.dataframe(pd.DataFrame([{
            "Lúc": a["ts"][:19].replace("T", " "), "Người": C.user_label(svc, a["user_id"]), "Hành động": a["action"],
            "Trường": a["field"] or "", "Trước": a["prev_value"] or "", "Sau": a["new_value"] or "", "Lý do": a["reason"] or ""}
            for a in svc.audit(user, cid)]), hide_index=True, use_container_width=True, height=300)
        st.caption("Nhật ký, lịch sử trạng thái và bản ghi phê duyệt chỉ được ghi thêm — CSDL có trigger chặn sửa / xóa.")

# ---------------------------------------------------------------- thao tác
with right:
    with st.container(border=True):
        ui.section("Xử lý hồ sơ")
        st.markdown(ui.kv({"Trạng thái": case["status_label"], "Cán bộ điều tra": C.user_label(svc, case["assignee_id"]),
                           "Ưu tiên": case["priority"]}), unsafe_allow_html=True)
        if case["due_date"] and case["status"] not in svc.terminal:
            left_days = C.days_left(case)
            (st.error if left_days < 0 else st.warning if left_days <= 1 else st.caption)(
                f"Hạn {case['due_date']} · {due_text(case)}")
        actions = svc.available_actions(user, cid)
        if case["status"] in svc.terminal:
            st.success("Hồ sơ đã đóng.")
        elif not actions:
            st.info(f"Vai trò **{cfg['roles'][role].split(' — ')[0]}** không có bước nào cần làm ở trạng thái này.")
        for a in actions:
            with st.expander(a["label"], expanded=len(actions) == 1):
                with st.form(f"act_{cid}_{a['action']}"):
                    kw = {}
                    if "assignee" in a["requires"]:
                        inv = [u for u in svc.users() if u["role"] == "investigator" and u["active"]]
                        load = {u["user_id"]: sum(1 for c in svc.list_cases("u_admin") if c["assignee_id"] == u["user_id"])
                                for u in inv}
                        kw["assignee"] = st.selectbox("Giao cho", list(load), format_func=lambda u: f"{C.user_label(svc, u)} "
                                                                                                    f"· đang giữ {load[u]}")
                    if "conclusion" in a["requires"]:
                        kw["conclusion"] = st.radio("Kết luận", list(cfg["conclusions"]), format_func=cfg["conclusions"].get)
                    if "findings" in a["requires"]:
                        kw["findings"] = st.text_area("Kết quả điều tra", height=110)
                    reason = st.text_area("Lý do / nhận xét" + (" (bắt buộc)" if "reason" in a["requires"] else ""), height=70)
                    if st.form_submit_button(a["label"], type="primary", use_container_width=True):
                        try:
                            new = svc.act(user, cid, a["action"], reason=reason, **kw)
                            st.session_state["case_flash"] = f"{cid}: {a['label']} → «{cfg['statuses'][new][0]}»."
                            C.focus(cid)
                            st.rerun()
                        except (C.PermissionDenied, C.WorkflowError) as exc:
                            st.error(str(exc))
        if st.button("Mở trong Investigation Workspace", icon=":material/travel_explore:", use_container_width=True):
            st.session_state["inv_focus"] = {"kind": "case", "id": cid}
            st.switch_page("views/investigation.py")

    if case["status"] not in svc.terminal and (svc.can(user, "reassign") or svc.can(user, "merge") or svc.can(user, "split")):
        with st.expander("Công cụ quản lý hồ sơ"):
            if svc.can(user, "reassign") and case["assignee_id"]:
                with st.form(f"reassign_{cid}"):
                    inv = [u["user_id"] for u in svc.users() if u["role"] == "investigator" and u["active"]
                           and u["user_id"] != case["assignee_id"]]
                    to = st.selectbox("Chuyển cho", inv, format_func=lambda u: C.user_label(svc, u))
                    why = st.text_input("Lý do chuyển")
                    if st.form_submit_button("Chuyển cán bộ"):
                        try:
                            svc.reassign(user, cid, to, why)
                            st.rerun()
                        except (C.PermissionDenied, C.WorkflowError) as exc:
                            st.error(str(exc))
            if svc.can(user, "merge"):
                with st.form(f"merge_{cid}"):
                    others = [c["case_id"] for c in svc.list_cases(user) if c["case_id"] != cid]
                    target = st.selectbox("Gộp hồ sơ này VÀO", others)
                    why = st.text_input("Lý do gộp (hồ sơ trùng)")
                    if st.form_submit_button("Gộp hồ sơ") and target:
                        try:
                            svc.merge(user, cid, target, why)
                            C.focus(target)
                            st.rerun()
                        except (C.PermissionDenied, C.WorkflowError) as exc:
                            st.error(str(exc))
            if svc.can(user, "split") and (len(case["accounts"]) > 1 or len(case["tx_keys"]) > 1):
                with st.form(f"split_{cid}"):
                    accs = st.multiselect("Tách các tài khoản", case["accounts"])
                    txs = st.multiselect("…và giao dịch", case["tx_keys"])
                    title = st.text_input("Tiêu đề hồ sơ mới")
                    why = st.text_input("Lý do tách")
                    if st.form_submit_button("Tách thành hồ sơ mới"):
                        try:
                            child = svc.split(user, cid, title or f"Tách từ {cid}", why, accounts=accs, tx_keys=txs)
                            C.focus(child)
                            st.rerun()
                        except (C.PermissionDenied, C.WorkflowError) as exc:
                            st.error(str(exc))
