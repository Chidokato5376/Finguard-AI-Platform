import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases as C
import core
import inference as inf
import ui

ui.header("Alert Center", "Giám sát và xử lý tập trung các giao dịch bị mô hình cảnh báo. Mức rủi ro là đề xuất của mô hình; "
          "trạng thái xử lý và điều tra do con người quyết định.")

STATUSES = ["Mới", "Đang điều tra", "Đã xác nhận nghi vấn", "Đã báo cáo STR", "Báo động giả", "Đã đóng"]
DONE = {"Đã báo cáo STR", "Báo động giả", "Đã đóng"}
NO_CASE = "Chưa mở hồ sơ"
LEVEL_NAME = {k: v[1] for k, v in core.LEVELS.items()}
SORTS = {"Điểm rủi ro cao nhất": ("score_he_thong", False), "Mới nhất": ("timestamp", False), "Cũ nhất": ("timestamp", True),
         "Tài khoản nhiều cảnh báo nhất": ("n_same", False)}

svc, user = C.service(), C.current_user()
df = core.sample()
alerts = df[df["level"] != "low"].sort_values("score_he_thong", ascending=False).copy()
alerts["alert_id"] = [f"ALR-{i + 1:05d}" for i in range(len(alerts))]
alerts["n_same"] = alerts.groupby("account_id", observed=True)["tx_id"].transform("size")
status = st.session_state.setdefault("alert_status", {})
alerts["status"] = alerts["alert_id"].map(lambda a: status.get(a, "Mới"))

# Hồ sơ đang gắn với từng cảnh báo: đọc từ cơ sở dữ liệu hồ sơ, chỉ những hồ sơ người dùng được xem.
wk, linked = C.window_keys(), {}
for c in svc.list_cases(user):
    full = svc.get_case(c["case_id"], user=user)
    for a in full["alerts"]:
        if a["tx_key"] in wk:
            linked[wk[a["tx_key"]]] = (c["case_id"], c["status_label"], C.user_label(svc, c["assignee_id"]))
info = [linked.get(int(t), ("—", NO_CASE, "—")) for t in alerts["tx_id"]]
alerts["case"], alerts["case_status"], alerts["analyst"] = zip(*info)

# ---------------------------------------------------------------- chỉ số
n, crit = len(alerts), int((alerts["level"] == "critical").sum())
new, closed = int((alerts["status"] == "Mới").sum()), int(alerts["status"].isin(DONE).sum())
ui.kpis([("Tổng cảnh báo", core.fmt_num(n), f"{core.fmt_pct(n / len(df), 2)} số giao dịch đã chấm", "accent"),
         ("Mức Chặn ngay", core.fmt_num(crit), "Đề xuất của mô hình", "critical"),
         ("Mức Cần xác minh", core.fmt_num(n - crit), "Đề xuất của mô hình", "medium"),
         ("Chưa xử lý", core.fmt_num(new), "Trạng thái Mới", ""),
         ("Đang xử lý", core.fmt_num(n - new - closed), "Trong phiên làm việc này", ""),
         ("Đã gắn hồ sơ", core.fmt_num(int((alerts["case"] != "—").sum())), "Theo hồ sơ bạn được xem", "low")])

# ---------------------------------------------------------------- thanh lọc
hours = sorted(df["timestamp"].dt.floor("h").unique())
FILTERS = {"al_q": "", "al_lv": [], "al_st": [], "al_cs": [], "al_cur": [], "al_hr": None, "al_multi": False}


def clear_filters() -> None:
    st.session_state.update(FILTERS)
    st.session_state["al_page"] = 1


for k, v in FILTERS.items():
    st.session_state.setdefault(k, v)
with st.container(border=True):
    f = st.columns([2, 1.25, 1.35, 1.45, 1.45, .95], vertical_alignment="bottom")
    q = f[0].text_input("Tìm kiếm", key="al_q", placeholder="Mã cảnh báo, giao dịch, tài khoản")
    lv = f[1].multiselect("Mức rủi ro", ["critical", "medium"], key="al_lv", format_func=LEVEL_NAME.get, placeholder="Tất cả")
    stt = f[2].multiselect("Trạng thái xử lý", STATUSES, key="al_st", placeholder="Tất cả")
    cst = f[3].multiselect("Trạng thái điều tra", sorted(alerts["case_status"].unique(), key=lambda s: s != NO_CASE), key="al_cs",
                           placeholder="Tất cả")
    hour = f[4].selectbox("Giờ giao dịch (13/09/2022)", hours, key="al_hr", index=None, placeholder="Tất cả",
                          format_func=lambda t: f"{pd.Timestamp(t):%H}:00–{pd.Timestamp(t):%H}:59")
    with f[5].popover("Lọc thêm", use_container_width=True):
        cur = st.multiselect("Tiền tệ", sorted(alerts["currency"].astype(str).unique()), key="al_cur", placeholder="Tất cả")
        multi = st.checkbox("Chỉ tài khoản có từ 2 cảnh báo", key="al_multi")

view = alerts if hour is None else alerts[alerts["timestamp"].dt.floor("h") == hour]
for values, col in ((lv, "level"), (stt, "status"), (cst, "case_status"), (cur, "currency")):
    if values:
        view = view[view[col].astype(str).isin(values)]
if multi:
    view = view[view["n_same"] >= 2]
if q.strip():
    s = q.strip().upper()
    view = view[view["alert_id"].str.contains(s, regex=False)
                | view["tx_id"].map(lambda v: f"TX-{int(v):06d}").str.contains(s, regex=False)
                | view["account_id"].astype(str).str.upper().str.contains(s, regex=False)
                | view["counterparty_id"].astype(str).str.upper().str.contains(s, regex=False)]
active = ([f"Tìm: {q.strip()}"] if q.strip() else []) + [LEVEL_NAME[v] for v in lv] + stt + cst + cur
active += [f"{pd.Timestamp(hour):%H}:00–{pd.Timestamp(hour):%H}:59"] if hour is not None else []
active += ["Tài khoản từ 2 cảnh báo"] if multi else []

# ---------------------------------------------------------------- hàng đợi + khung chi tiết
t1, t2, t3, t4, t5 = st.columns([3.4, 1.7, .9, 1, 1], vertical_alignment="center")
t1.markdown(f'<div class="fg-sec">Hàng đợi cảnh báo · {core.fmt_num(len(view))}</div>'
            + ('<div>' + "".join(ui.badge(a, "info") for a in active) + "</div>" if active else
               '<div class="fg-src">Chưa áp dụng bộ lọc. Chọn một dòng để xem chi tiết.</div>'), unsafe_allow_html=True)
order = t2.selectbox("Sắp xếp", list(SORTS), label_visibility="collapsed")
size = t3.selectbox("Số dòng mỗi trang", [25, 50, 100], format_func=lambda v: f"{v} dòng", label_visibility="collapsed")
t4.button("Xoá bộ lọc", on_click=clear_filters, disabled=not active, use_container_width=True, icon=":material/filter_alt_off:")
view = view.sort_values(SORTS[order][0], ascending=SORTS[order][1], kind="stable")

table = pd.DataFrame({
    "Mã cảnh báo": view["alert_id"], "Mức rủi ro": view["level"].map(LEVEL_NAME).astype(str),
    "Điểm": (100 * view["score_he_thong"]).round(3), "Tài khoản": view["account_id"].astype(str), "Số tiền": view["amount"].round(2),
    "Tiền tệ": view["currency"].astype(str), "Giờ": view["timestamp"].dt.strftime("%H:%M:%S"), "Xử lý": view["status"],
    "Điều tra": view["case_status"], "Đối tác": view["counterparty_id"].astype(str),
    "Giao dịch": view["tx_id"].map(lambda v: f"TX-{int(v):06d}"), "Hồ sơ": view["case"], "Cán bộ": view["analyst"]})
t5.download_button("Xuất CSV", table.to_csv(index=False).encode("utf-8-sig"), "canh_bao_finguard.csv", "text/csv",
                   use_container_width=True, icon=":material/download:", help="Xuất đúng các dòng đang khớp bộ lọc.")
if view.empty:
    st.info("Không có cảnh báo nào khớp bộ lọc. Bấm **Xoá bộ lọc** để xem lại toàn bộ hàng đợi.")
    st.stop()

pages = int(np.ceil(len(view) / size))
st.session_state["al_page"] = min(max(int(st.session_state.get("al_page", 1)), 1), pages)
page = st.session_state["al_page"]
left, right = st.columns([1.75, 1], gap="medium")
with left:
    part = table.iloc[(page - 1) * size: page * size]
    event = st.dataframe(
        part.style.apply(ui.level_text, subset=["Mức rủi ro", "Xử lý"]).format({"Số tiền": lambda v: core.fmt_num(v, 2)}),
        hide_index=True, use_container_width=True, height=560, row_height=32, on_select="rerun", selection_mode="single-row",
        key=f"al_table_{page}_{size}_{order}",
        column_config={"Điểm": st.column_config.ProgressColumn(min_value=99.0, max_value=100.0, format="%.3f", width=110,
                                                               help="Phân vị điểm mô hình so với 4,6 triệu giao dịch validation."),
                       "Mã cảnh báo": st.column_config.TextColumn(width=92), "Mức rủi ro": st.column_config.TextColumn(width=100),
                       "Tài khoản": st.column_config.TextColumn(width=150), "Số tiền": st.column_config.Column(width=108),
                       "Tiền tệ": st.column_config.TextColumn(width=82), "Giờ": st.column_config.TextColumn(width=68),
                       "Xử lý": st.column_config.TextColumn(width=105), "Điều tra": st.column_config.TextColumn(width=120)})
    p1, p2, p3 = st.columns([3, 1, 1], vertical_alignment="center")
    p1.caption(f"Trang {page}/{pages} · dòng {(page - 1) * size + 1}–{min(page * size, len(view))} trong {core.fmt_num(len(view))}. "
               "Kéo ngang để xem đối tác, mã giao dịch, hồ sơ và cán bộ.")
    if p2.button("Trang trước", disabled=page <= 1, use_container_width=True):
        st.session_state["al_page"] = page - 1
        st.rerun()
    if p3.button("Trang sau", disabled=page >= pages, use_container_width=True):
        st.session_state["al_page"] = page + 1
        st.rerun()
rows = event.selection.rows if event and hasattr(event, "selection") else []
sel = view.iloc[(page - 1) * size + (rows[0] if rows and rows[0] < len(part) else 0)]
tx_id, tx = int(sel["tx_id"]), f"TX-{int(sel['tx_id']):06d}"
prob = float(core.probability(np.array([sel["score_he_thong"]]))[0])

with right, st.container(border=True):
    st.markdown(f'<div class="fg-kicker">Chi tiết cảnh báo</div><div class="fg-sec" style="font-size:18px">{sel["alert_id"]} · {tx}</div>'
                f'<div style="margin-top:4px">{ui.badge(LEVEL_NAME[sel["level"]], sel["level"])}{ui.badge("Xử lý: " + sel["status"])}'
                f'{ui.badge("Điều tra: " + sel["case_status"], "info" if sel["case"] != "—" else "")}</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    alert_row = svc.alert_by_key(C.key_of(tx_id))
    existing = svc.open_case_of_alert(alert_row["alert_id"]) if alert_row else None
    if existing:
        if b1.button(f"Mở {existing}", key=f"oc_{sel['alert_id']}", type="primary", use_container_width=True, icon=":material/folder_open:"):
            C.focus(existing)
            st.switch_page("views/case_workspace.py")
    elif b1.button("Mở hồ sơ điều tra", type="primary", key=f"nc_{sel['alert_id']}", use_container_width=True, icon=":material/create_new_folder:",
                   help="Tạo hồ sơ nguồn «Phát hiện nội bộ», gắn sẵn cảnh báo, giao dịch và hai tài khoản."):
        try:
            alert_id = C.register_window_alert(svc, user, tx_id)
            cid = svc.create_case(user, "INTERNAL_DETECTION", f"Cảnh báo {tx} · {LEVEL_NAME[sel['level']]}",
                                  priority="Khẩn" if sel["level"] == "critical" else "Trung bình",
                                  accounts=[str(sel["account_id"]), str(sel["counterparty_id"])],
                                  tx_keys=[C.key_of(tx_id)], alert_ids=[alert_id], source_ref=alert_id,
                                  source_detail={"Nguồn": "Alert Center — engine FinGuard", "Mã cảnh báo web": sel["alert_id"]})
            status[sel["alert_id"]] = "Đang điều tra"
            C.focus(cid)
            st.switch_page("views/case_workspace.py")
        except (C.PermissionDenied, C.WorkflowError) as exc:
            st.error(str(exc))
    if b2.button("Điều tra", key=f"inv_{sel['alert_id']}", use_container_width=True, icon=":material/travel_explore:",
                 help="Mở cảnh báo này trong Investigation Workspace."):
        st.session_state["inv_focus"] = {"kind": "alert", "tx_id": tx_id}
        st.switch_page("views/investigation.py")

    tab_sum, tab_why, tab_rel, tab_log = st.tabs(["Tổng quan", "Giải thích", "Liên quan", "Lịch sử"])
    with tab_sum:
        st.markdown(ui.kv({
            "Tài khoản gửi": sel["account_id"], "Tài khoản nhận": sel["counterparty_id"],
            "Số tiền": f"{core.fmt_num(sel['amount'], 2)} {sel['currency']}", "Thời điểm": f"{pd.Timestamp(sel['timestamp']):%H:%M:%S · %d/%m/%Y}",
            "Điểm rủi ro": f"{core.dec(100 * sel['score_he_thong'], 3)} / 100", "Xác suất ước tính": core.fmt_pct(prob, 1),
            "Cảnh báo cùng tài khoản": int(sel["n_same"]), "Cán bộ phụ trách": sel["analyst"],
            "Thực thi giao dịch": "Chưa chặn: hệ thống chỉ đề xuất"}), unsafe_allow_html=True)
        st.caption(f"Đề xuất: {core.LEVELS[sel['level']][2]}")
        picked = st.selectbox("Cập nhật trạng thái xử lý (lưu trong phiên này)", STATUSES, index=STATUSES.index(sel["status"]),
                              key=f"st_{sel['alert_id']}")
        if picked != sel["status"]:
            status[sel["alert_id"]] = picked
            st.rerun()
        if st.toggle("Hiện nhãn thật (kiểm chứng)", value=False):
            st.markdown("Nhãn AMLWorld: " + (f"**rửa tiền** · {sel['laundering_pattern'] or 'UNSPECIFIED'}"
                                             if bool(sel["label"]) else "hợp lệ"))
    with tab_why:
        if inf.shap_available():
            x = df.iloc[[tx_id]]
            _, sv = inf.shap_values(x)
            feats, top = core.features(), np.argsort(-np.abs(sv[0]))[:7][::-1]
            names = [inf.factor_text(feats[j], float(x.iloc[0][feats[j]]), float(sv[0][j]))[:-2] for j in top]
            fig = go.Figure(go.Bar(x=sv[0][top], y=[t if len(t) <= 46 else t[:45] + "…" for t in names], orientation="h", hovertext=names,
                                   hoverinfo="text+x", marker_color=[ui.RED if v > 0 else ui.GREEN for v in sv[0][top]]))
            fig.update_layout(xaxis_title="Đóng góp SHAP (log-odds)")
            fig.update_yaxes(automargin=True, tickfont=dict(size=11))
            st.plotly_chart(ui.style(fig, 290, legend=False), use_container_width=True, config={"displayModeBar": False})
            st.caption("Đỏ: đẩy rủi ro lên. Xanh: kéo rủi ro xuống. SHAP giải thích mô hình, không phải bằng chứng pháp lý.")
        else:
            st.info("Máy chủ này chưa có thư viện SHAP nên không giải thích được.")
    with tab_rel:
        flow = core.money_flow(df, sel)
        st.caption(f"{len(flow)} giao dịch trong ±24 giờ, cách cảnh báo tối đa 2 bước.")
        lv_flow = [LEVEL_NAME[v] for v in core.level_of(flow["score_he_thong"].to_numpy())]
        st.dataframe(pd.DataFrame({
            "Thời điểm": pd.to_datetime(flow["timestamp"]).dt.strftime("%d/%m %H:%M"), "Từ": flow["account_id"].astype(str),
            "Đến": flow["counterparty_id"].astype(str), "Số tiền": flow["amount"].round(2), "Mức": lv_flow,
        }).style.apply(ui.level_text, subset=["Mức"]).format({"Số tiền": lambda v: core.fmt_num(v, 2)}),
            hide_index=True, use_container_width=True, height=330)
    with tab_log:
        if existing and sel["case"] == existing:
            case = svc.get_case(existing, user=user)
            st.caption(f"Lịch sử trạng thái của {existing}, đọc từ cơ sở dữ liệu hồ sơ.")
            st.dataframe(pd.DataFrame([{
                "Lúc": h["created_at"][:16].replace("T", " "), "Sang": svc.cfg["statuses"][h["to_status"]][0],
                "Người": C.user_label(svc, h["actor_id"]), "Lý do": h["reason"] or ""} for h in case["history"]]),
                hide_index=True, use_container_width=True)
        else:
            st.info("Chưa có lịch sử điều tra. Lịch sử và nhật ký kiểm toán bắt đầu khi mở hồ sơ.")
st.markdown(f'<div class="fg-src">Dữ liệu tới {pd.Timestamp(core.results()["window"][1]):%H:%M %d/%m/%Y} · AMLWorld HI-Medium (mô phỏng), '
            "chấm bằng GBDT M2s · không có luồng thời gian thực.</div>", unsafe_allow_html=True)
