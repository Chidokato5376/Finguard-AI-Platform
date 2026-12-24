import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import cases as C
import core
import inference as inf
import ui

df = core.sample()
res = core.results()
th = res["thresholds"]
clusters = inf.alert_clusters()
alerts = df[df["level"] != "low"]

svc, user = C.service(), C.current_user()
cases = svc.list_cases(user)
ui.header("Overview Dashboard", "Tình hình cảnh báo, tồn đọng điều tra và rủi ro mạng lưới trong khung 09:00–12:00 ngày 13/09/2022. "
          "Dữ liệu mô phỏng AMLWorld HI-Medium (tập validation), chấm bằng GBDT M2s.")

n_crit = int((df["level"] == "critical").sum())
ui.kpis([("Giao dịch đã chấm", core.fmt_num(len(df)), "Khung 3 giờ", "accent"),
         ("Cảnh báo", core.fmt_num(len(alerts)), f"{core.fmt_pct(len(alerts) / len(df), 2)} tổng số giao dịch", "medium"),
         ("Mức Chặn ngay", core.fmt_num(n_crit), "Đề xuất của mô hình", "critical"),
         ("Tài khoản rủi ro cao", core.fmt_num(df.loc[df["level"] == "critical", "account_id"].nunique()), "Gửi ít nhất 1 GD mức Chặn ngay", "critical"),
         ("Cụm mạng đáng ngờ", len(clusters), "Từ 3 tài khoản, nối bằng GD cảnh báo", "accent"),
         ("Hồ sơ đang mở", len(cases), f"{sum(c['status'] == 'NEW' for c in cases)} hồ sơ chưa đánh giá", "low")])

left, mid, right = st.columns([1.9, 1, 1.05], gap="medium")
with left, st.container(border=True):
    ui.section("Diễn biến giám sát", "Mỗi 10 phút: cảnh báo theo mức (trên), tổng giao dịch (dưới)")
    t = df.assign(t=df["timestamp"].dt.floor("10min")).groupby(["t", "level"], observed=True).size().unstack(fill_value=0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.65, .35], vertical_spacing=.08)
    for lv, name, color in (("critical", "Chặn ngay", ui.RED), ("medium", "Cần xác minh", ui.AMBER)):
        fig.add_trace(go.Bar(x=t.index, y=t[lv], name=name, marker_color=color), row=1, col=1)
    fig.add_trace(go.Bar(x=t.index, y=t.sum(axis=1), name="Tổng giao dịch", marker_color="#355A86"), row=2, col=1)
    fig.update_layout(barmode="stack", bargap=.18)
    st.plotly_chart(ui.style(fig, 300), use_container_width=True, config={"displayModeBar": False})
with mid, st.container(border=True):
    ui.section("Cảnh báo theo mức", f"{core.fmt_num(len(alerts))} cảnh báo")
    fig = go.Figure(go.Pie(labels=["Chặn ngay", "Cần xác minh"], values=[n_crit, len(alerts) - n_crit], hole=.68, sort=False,
                           marker=dict(colors=[ui.RED, ui.AMBER], line=dict(color=ui.PANEL, width=2)), textinfo="value", textfont=dict(color="#fff", size=13)))
    fig.add_annotation(text=f"<b>{core.fmt_num(len(alerts))}</b><br>cảnh báo", showarrow=False, font=dict(size=16, color="#E3EAF3"))
    st.plotly_chart(ui.style(fig, 300), use_container_width=True, config={"displayModeBar": False})
with right, st.container(border=True):
    ui.section("Tồn đọng điều tra", "Hồ sơ đang mở theo trạng thái, trong phạm vi bạn được xem")
    names = {k: v[0] for k, v in svc.cfg["statuses"].items() if k not in svc.terminal}
    back = pd.Series([c["status"] for c in cases]).value_counts().reindex(list(names), fill_value=0)
    back = back[back > 0][::-1]
    if back.empty:
        st.info("Không có hồ sơ đang mở.")
    else:
        fig = go.Figure(go.Bar(x=back.values, y=[names[k] for k in back.index], orientation="h", marker_color=ui.CYAN, text=back.values,
                               textposition="outside", cliponaxis=False))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(automargin=True)
        st.plotly_chart(ui.style(fig, 300, legend=False), use_container_width=True, config={"displayModeBar": False})

left, right = st.columns([1.9, 1], gap="medium")
with left, st.container(border=True):
    ui.section("Cảnh báo mới nhất", "12 cảnh báo gần nhất trong khung dữ liệu")
    recent = alerts.sort_values("timestamp", ascending=False).head(12)
    st.dataframe(pd.DataFrame({
        "Giờ": recent["timestamp"].dt.strftime("%H:%M:%S"), "Mức rủi ro": [core.LEVELS[v][1] for v in recent["level"]],
        "Điểm": (100 * recent["score_he_thong"]).round(3), "Tài khoản": recent["account_id"].astype(str),
        "Đối tác": recent["counterparty_id"].astype(str), "Số tiền": recent["amount"].round(2), "Tiền tệ": recent["currency"].astype(str),
        "Giao dịch": recent["tx_id"].map(lambda v: f"TX-{int(v):06d}")}).style.apply(ui.level_text, subset=["Mức rủi ro"])
        .format({"Số tiền": lambda v: core.fmt_num(v, 2), "Điểm": lambda v: core.dec(v, 3)}),
        hide_index=True, use_container_width=True, height=330, row_height=32)
    if st.button("Mở Alert Center", icon=":material/arrow_forward:"):
        st.switch_page("views/alert_center.py")
with right, st.container(border=True):
    ui.section("Cụm mạng lớn nhất", "Số tài khoản mỗi cụm")
    if clusters.empty:
        st.info("Không có cụm từ 3 tài khoản.")
    else:
        big = clusters.head(8)[::-1]
        fig = go.Figure(go.Bar(x=big["accounts"], y=big["cluster"], orientation="h", marker_color="#8E8CF0", text=big["accounts"],
                               textposition="outside", cliponaxis=False, customdata=big[["transactions", "critical"]],
                               hovertemplate="%{y}: %{x} tài khoản<br>%{customdata[0]} GD cảnh báo, %{customdata[1]} mức Chặn ngay<extra></extra>"))
        fig.update_xaxes(visible=False)
        st.plotly_chart(ui.style(fig, 300, legend=False), use_container_width=True, config={"displayModeBar": False})
        share = float((clusters["label_share"] * clusters["transactions"]).sum() / clusters["transactions"].sum())
        st.caption(f"{len(clusters)} cụm, {int(clusters['accounts'].sum())} tài khoản. Đối chiếu nhãn AMLWorld: "
                   f"{core.fmt_pct(share, 0)} GD bị cảnh báo trong các cụm đúng là rửa tiền.")

with st.container(border=True):
    ui.section("Phân bố xác suất rửa tiền ước tính", "Số giao dịch theo dải xác suất, thang log. Điểm hiệu chỉnh đẳng trương trên validation.")
    p = core.probability(df["score_he_thong"].to_numpy())
    bins = [0, 0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0001]
    names = ["< 0,1%", "0,1–1%", "1–5%", "5–20%", "20–50%", "50–80%", "≥ 80%"]
    cut = pd.cut(p, bins, labels=names, right=False).value_counts().reindex(names)
    fig = go.Figure(go.Bar(x=names, y=cut.values, text=[core.fmt_num(v) for v in cut.values], textposition="outside", cliponaxis=False,
                           marker_color=["#2A4A70", "#2F5A8C", "#3B73B4", ui.CYAN, ui.AMBER, ui.ORANGE, ui.RED]))
    fig.update_yaxes(type="log", title="Số giao dịch")
    st.plotly_chart(ui.style(fig, 260, legend=False), use_container_width=True, config={"displayModeBar": False})

te = res.get("test_eval", {})
st.subheader(f"Hiệu năng {core.model_name()} — kiểm định độc lập trên tập test HI-Medium "
             f"({core.fmt_num(te.get('rows', 0))} giao dịch, chạy một lần)")
mt = te.get("models", {}).get("G_M2s", {})
kk = st.columns(4)
k, k2 = kk[:2], kk[2:]
if mt:
    k[0].metric("PR-AUC test (5 seed)", f"{core.dec(mt['auprc_mean'], 3)} ± {core.dec(mt['auprc_std'], 3)}")
    k[1].metric("Precision của 1.000 cảnh báo đầu (test)", core.fmt_pct(mt["precision@1000_mean"], 1))
    s42 = mt["seed42"]
    k2[0].metric("Mức Chặn ngay (test): Precision / Recall",
                 f"{core.fmt_pct(s42['critical_precision'], 0)} / {core.fmt_pct(s42['critical_recall'], 0)}")
    k2[1].metric("Vụ có kiểu hình được phát hiện (test)",
                 core.fmt_pct(te["case_recall"]["G_M2s"]["mọi vụ có nhãn kiểu hình"], 1),
                 help="Vụ được tính là phát hiện khi có ít nhất một giao dịch từ mức Cần xác minh trở lên.")
else:
    k[0].metric("Mức Chặn ngay (val): Precision / Recall",
                f"{core.fmt_pct(th['critical_precision'], 0)} / {core.fmt_pct(th['critical_recall'], 0)}")
ui.source_note("prototype/bundle/results.json ← reports/phase_08_validation (giao thức đăng ký trước, 5 seed). "
               "Ngưỡng chọn trên val-chọn. Chi tiết ở trang Model Insights.")
