import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases
import core
import forecast as fc
import forecast_ui
import inference as inf
import ui
from src.forecast import feedback

NODE = {"center": ("Tài khoản đang xem", "#F4FAFF", 22), "member": ("Thành viên cụm", "#F4FAFF", 16),
        "in": ("Đã gửi tiền tới", "#7C93AD", 10), "out": ("Đối tác đã có", ui.CYAN, 11),
        "new": ("Đối tác mới sau dự báo", ui.AMBER, 14)}

ui.header("Dự báo mạng lưới", "ANPI đọc mạng giao dịch tới một thời điểm rồi dự báo 3 ngày tiếp theo: tài khoản nào sắp có "
          "thêm đối tác mới, cụm nào sắp chuyển tiền ra ngoài, và điều gì thay đổi nếu phong toả một tài khoản.")
if not fc.available():
    st.error("Thiếu gói dự báo prototype/bundle/network_forecast/. Dựng lại: "
             "`python -X utf8 scripts/anpi_forecast.py --slice confirm --bundle`")
    st.stop()
st.info("Đây là danh sách ưu tiên theo dõi. Dự báo **không** đi vào điểm rủi ro, **không** tạo cảnh báo và **không** phải "
        "kết luận về rửa tiền: tài khoản có thêm đối tác có thể hoàn toàn hợp pháp.", icon="🔭")

meta = fc.meta()
options = [p["as_of"] for p in fc.periods()]
pick = st.selectbox("Kỳ dự báo", options, format_func=lambda a: fc.label(fc.period(a)))
p = fc.period(pick)

m = st.columns(4)
m[0].metric("Giao dịch ANPI được thấy", core.fmt_num(p["transactions"]), help="Chỉ giao dịch tới đúng lúc lập dự báo.")
m[1].metric("Tài khoản được xếp hạng", core.fmt_num(p["accounts"]))
if p["finished"]:
    a, c = p["metrics"]["accounts"], p["metrics"]["clusters"]
    m[2].metric("Tài khoản đoán đúng", f"{a['top_k'][meta['gate']['accounts']['rank_by']]}/{a['k']} đầu",
                help=f"Chọn bừa {a['k']} tài khoản thì trung bình đúng {core.dec(a['k'] * a['base_rate'], 1)}.")
    m[3].metric("Cụm đoán đúng", f"{c['top_k'][meta['gate']['clusters']['rank_by']]}/{min(c['k'], c['n'])} đầu",
                help=f"Chọn bừa {c['k']} cụm thì trung bình đúng {core.dec(c['k'] * c['base_rate'], 1)}.")
else:
    m[2].metric("Tài khoản đoán đúng", "Chờ kết quả", help="Dữ liệu được phép dùng kết thúc trước khi hết 3 ngày.")
    m[3].metric("Cụm đoán đúng", "Chờ kết quả", help="Dữ liệu được phép dùng kết thúc trước khi hết 3 ngày.")


def edge_traces(fig, g, pos):
    for new, color, width, name in ((False, "#3A5673", 1.2, "Quan hệ đã có"), (True, ui.AMBER, 2, "Quan hệ mới sau dự báo")):
        part = g[(g["new"] == new) & g["src"].isin(pos.keys()) & g["dst"].isin(pos.keys())]
        xs, ys = [], []
        for r in part.itertuples():
            xs += [pos[r.src][0], pos[r.dst][0], None]
            ys += [pos[r.src][1], pos[r.dst][1], None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width), name=name,
                                     hoverinfo="skip"))


def node_traces(fig, g, pos, labels):
    sent = g.groupby("src")["usd"].sum()
    got = g.groupby("dst")["usd"].sum()
    for role, (name, color, size) in NODE.items():
        ids = [a for a in pos if pos[a][2] == role]
        if not ids:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[a][0] for a in ids], y=[pos[a][1] for a in ids], name=name,
            mode="markers+text" if role in labels else "markers", textposition="top left" if role == "center" else "top center",
            text=[a for a in ids] if role in labels else None, textfont=dict(size=11, color="#C5D3E1"),
            marker=dict(size=size, color=color, line=dict(width=2, color=ui.NAVY)),
            hovertext=[f"{a}<br>Gửi trong hình: {core.fmt_num(sent.get(a, 0))} USD<br>"
                       f"Nhận trong hình: {core.fmt_num(got.get(a, 0))} USD" for a in ids], hoverinfo="text"))


def draw(fig, height, key):
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(ui.style(fig, height).update_layout(margin=dict(l=40, r=40, t=30, b=8)), use_container_width=True, key=key)


tab_acc, tab_clu, tab_frz, tab_check = st.tabs(["Tài khoản sắp có thêm đối tác", "Cụm sắp chuyển tiền ra ngoài",
                                                "Kịch bản phong toả", "Đối chiếu với thực tế"])
with tab_acc:
    acc = fc.accounts(pick)
    alerts = inf.account_risk()["alerts"]
    flagged = acc["account"].map(alerts).fillna(0).astype(int)
    st.markdown(f"**{len(acc)} tài khoản nên theo dõi trước.** Dự báo đúng khi tài khoản gửi tiền cho ít nhất "
                f"{meta['min_new']} người nhận chưa từng gửi trong {meta['horizon_days']} ngày tới.")
    st.caption("Xếp theo ANPI." if fc.ranked_by_anpi("accounts") else
               "Xếp theo cách đơn giản, vì ANPI chưa hơn cách này ở lần kiểm định.")
    table = pd.DataFrame({"Hạng": acc["rank"], "Tài khoản": acc["account"],
                          "Đối tác mới, 7 ngày qua": acc["new_7d"], "Số ngày từng có đối tác mới": acc["new_days"],
                          "Đối tác đã có": acc["partners"]})
    if flagged.any():
        table["Cảnh báo trên web"] = flagged
    table["Kết quả"] = [fc.verdict(r) for r in acc.itertuples()]
    if p["finished"]:
        table["Đối tác mới thật"] = acc["n_new"]
    st.dataframe(table, hide_index=True, use_container_width=True, height=330)
    if not flagged.any():
        st.caption("Chưa tài khoản nào trong danh sách này có cảnh báo của GBDT ở khung dữ liệu trên web. Hai hệ trả lời hai "
                   "câu hỏi khác nhau, nên danh sách không trùng là bình thường.")
    who = st.selectbox("Xem mạng quanh tài khoản", acc["account"], key=f"acc_{pick}",
                       format_func=lambda a: f"#{int(acc.set_index('account').loc[a, 'rank'])} · {a}")
    row = next(acc[acc["account"] == who].itertuples())
    g = fc.links(pick, who)
    pos = fc.account_layout(g, who)
    left, right = st.columns([2.2, 1])
    with left:
        fig = go.Figure()
        edge_traces(fig, g, pos)
        node_traces(fig, g, pos, ("center",))
        draw(fig, 440, "g_acc")
        st.caption("Tiền đi từ trái sang phải. Hình chỉ vẽ tối đa 25 quan hệ gần nhất trước lúc lập dự báo.")
    with right:
        st.metric("Hạng theo dõi", f"#{row.rank}")
        st.markdown(f"**Vì sao:** {fc.account_reason(row)}.")
        st.markdown(f"**Kết quả thật:** {fc.outcome_text('accounts', row)}.")

with tab_clu:
    clu = fc.clusters(pick)
    st.markdown(f"**{len(clu)} cụm nên theo dõi trước.** ANPI tìm ra cụm. Dự báo đúng khi một thành viên vừa nhận tiền rồi "
                f"chuyển tiếp 85–100% ra tài khoản ngoài cụm trong {meta['horizon_days']} ngày tới.")
    if fc.ranked_by_anpi("clusters"):
        st.caption("Xếp theo ANPI.")
    else:
        st.caption("Thứ tự xếp theo số lần cụm đã chuyển tiền ra ngoài trong 7 ngày qua, không theo mô phỏng của ANPI: ở lần "
                   "kiểm định, cách đơn giản này đoán đúng hơn.")
    if clu.empty:
        st.info("Kỳ này không có cụm nào.")
    else:
        table = pd.DataFrame({
            "Hạng": clu["rank"], "Cụm": clu["cluster"], "Số tài khoản": clu["size"],
            "Lần chuyển ra ngoài, 7 ngày qua": clu["past_forward"], "Giao dịch gửi đi, 7 ngày qua": clu["recent_outflow"],
            "Kết quả": [fc.verdict(r) for r in clu.itertuples()]})
        if p["finished"]:
            table["Tài khoản ngoài cụm đã nhận"] = clu["n_out"]
        st.dataframe(table, hide_index=True, use_container_width=True, height=300)
        cid = st.selectbox("Xem cụm", clu["cluster"], key=f"clu_{pick}")
        row = next(clu[clu["cluster"] == cid].itertuples())
        members = set(row.members)
        g = fc.links(pick, cid)
        graph = nx.Graph()
        graph.add_nodes_from(sorted(members))
        graph.add_edges_from(zip(g["src"], g["dst"]))
        xy = nx.spring_layout(graph, seed=3, k=1.6 / max(graph.number_of_nodes(), 1) ** 0.5, iterations=150)
        fresh = set(g.loc[g["new"], "dst"]) | set(g.loc[g["new"], "src"])
        known = g[~g["new"]]
        seen = set(known["src"]) | set(known["dst"])
        paid = set(g.loc[g["src"].isin(members), "dst"])
        pos = {a: (float(x), float(y), "member" if a in members else "new" if a in fresh - seen else
                   "out" if a in paid else "in") for a, (x, y) in xy.items()}
        left, right = st.columns([2.2, 1])
        with left:
            fig = go.Figure()
            edge_traces(fig, g, pos)
            node_traces(fig, g, pos, ("member",) if len(members) <= 8 else ())
            draw(fig, 460, "g_clu")
            st.caption("Hình chỉ vẽ tối đa 25 quan hệ trước lúc lập dự báo, ưu tiên quan hệ trong cụm.")
        with right:
            st.metric("Số tài khoản trong cụm", int(row.size))
            st.markdown(f"**Vì sao:** {fc.cluster_reason(row)}.")
            st.markdown(f"**Kết quả thật:** {fc.outcome_text('clusters', row)}.")
            with st.expander("Danh sách thành viên"):
                st.code("\n".join(sorted(members)), language=None)

with tab_frz:
    if not fc.freeze_available():
        st.info("Chưa có gói kịch bản. Dựng bằng: `python -X utf8 scripts/anpi_simulate.py --bundle`")
    else:
        info, frz = fc.simulation(), fc.freeze_accounts()
        st.markdown(f"**Nếu phong toả một tài khoản, ai mất nguồn tiền?** Có {core.fmt_num(len(frz))} tài khoản dính cảnh báo trong "
                    "khung dữ liệu trên web, xếp theo số giao dịch sẽ bị chặn. Phần này không đổi theo kỳ dự báo ở trên.")
        only = st.toggle("Chỉ tài khoản có tác động rõ", value=True, help="Tác động rõ: số giao dịch bị chặn lớn hơn dao động giữa các "
                         "lần mô phỏng.")
        pool = frz[frz["distinct"]] if only else frz
        one = st.selectbox(f"Tài khoản ({core.fmt_num(len(pool))})", pool["account"], key="frz_pick",
                           help="Gõ mã để tìm.")
        if one:
            forecast_ui.freeze_panel(one, "page")

with tab_check:
    gate = meta["gate"]
    ga, gc = gate["accounts"], gate["clusters"]
    best_a = max(meta["baselines"]["accounts"], key=lambda c: ga["ap_mean"][c])
    best_c = max(meta["baselines"]["clusters"], key=lambda c: gc["ap_mean"][c])
    st.markdown("#### Tài khoản sắp có thêm đối tác")
    st.dataframe(fc.history("accounts"), hide_index=True, use_container_width=True)
    st.markdown(
        f"Chất lượng xếp hạng (AP, càng gần 1 càng tốt): ANPI **{core.dec(ga['ap_mean']['anpi'])}**, cách đơn giản tốt nhất "
        f"**{core.dec(ga['ap_mean'][best_a])}** ({meta['baselines']['accounts'][best_a]}). ANPI hơn cách này ở "
        f"{ga['wins'][best_a]}/{ga['periods']} kỳ, nhưng mức hơn nhỏ. Phần lớn sức dự báo đến từ thói quen mở đối tác mới "
        "của chính tài khoản.")
    st.markdown("#### Cụm sắp chuyển tiền ra ngoài")
    st.dataframe(fc.history("clusters"), hide_index=True, use_container_width=True)
    exits = sum(q["metrics"]["cluster_exits"] for q in meta["periods"] if q["finished"])
    fresh_exits = sum(q["metrics"]["cluster_exits_new_partner"] for q in meta["periods"] if q["finished"])
    st.markdown(
        f"AP: mô phỏng của ANPI **{core.dec(gc['ap_mean']['anpi'])}**, cách đơn giản tốt nhất "
        f"**{core.dec(gc['ap_mean'][best_c])}** ({meta['baselines']['clusters'][best_c]}). Trong {exits} tài khoản ngoài cụm "
        f"nhận tiền, chỉ {fresh_exits} tài khoản là đối tác mới, nên danh sách này nói về cụm **còn hoạt động**, không phải "
        "mạng đang hình thành.")
    if fc.freeze_available():
        sim = fc.simulation()
        fz, name = sim["freeze_gate"], {"last_week": "đếm lại đúng các ngày đó tuần trước"}
        st.markdown("#### Mô phỏng quy mô toàn mạng")
        st.dataframe(fc.network_check(), hide_index=True, use_container_width=True)
        st.markdown(("Đạt cả ba điều kiện." if sim["network_gate"]["passed"] else
                     "Chưa đạt đủ ba điều kiện, nên web **không** hiện dự báo tổng số giao dịch hay số cặp mới của toàn mạng.")
                    + " Đo trên một nhóm ngân hàng chưa từng dùng khi chỉnh mô hình.")
        st.markdown("**Chạy lặp lại, không chỉnh mô hình:**")
        st.dataframe(fc.network_repeats(), hide_index=True, use_container_width=True)
        st.caption("Hai lần sau dùng để xem mức sai có ổn định không. Kết luận của lần chấm chính giữ nguyên. Cả ba nhóm cùng nằm trong "
                   "những ngày 01–15/09/2022, nên chưa kiểm tra được với thời gian khác.")
        st.markdown("#### Kịch bản phong toả")
        st.markdown(
            f"Số giao dịch một tài khoản sẽ gửi: mô phỏng sai trung bình **{core.dec(fz['mae']['anpi'], 2)}** giao dịch, cách đơn giản tốt "
            f"nhất ({name[fz['point_by']]}) sai **{core.dec(fz['mae'][fz['point_by']], 2)}**, nên con số chính lấy theo cách đơn giản. "
            f"Khoảng mô phỏng chứa số thật ở {core.dec(100 * fz['covered'], 0)}% tài khoản có gửi tiền trong 7 ngày trước đó.")
        r2 = sim["round2"]["freeze"]
        st.markdown(
            f"Chấm riêng nhóm giống tài khoản bị cảnh báo (vừa mở đối tác mới, lập kịch bản lúc 12:00): khoảng đúng ở "
            f"**{r2['covered']}/{r2['accounts']}** tài khoản. Nhưng phần lớn nhóm này không gửi thêm giao dịch nào; trong {r2['senders']} tài "
            f"khoản có gửi, khoảng chỉ đúng **{r2['covered_senders']}**. Ở nhóm này mô phỏng sai {core.dec(r2['mae']['anpi'], 2)} giao dịch, "
            f"cách đếm tuần trước sai {core.dec(r2['mae']['last_week'], 2)}, tức là con số chính **không còn** là cách tốt nhất, dù chênh lệch "
            "nhỏ.")
        st.markdown("Không ai quan sát được điều xảy ra sau một lần phong toả thật, nên phần phản ứng của khách hàng chưa kiểm chứng được.")
    st.markdown("#### Phản hồi từ hồ sơ đã duyệt")
    approved, demo = feedback.approved_accounts(cases.DB_PATH)
    st.markdown(f"Có **{len(approved)}** tài khoản thuộc vụ đã được người có thẩm quyền duyệt (không tính {demo} tài khoản của hồ sơ minh "
                f"họa). Cần ít nhất {feedback.MIN_CONFIRMED} để chấm riêng phần liên quan rửa tiền"
                + ("." if len(approved) >= feedback.MIN_CONFIRMED else ", nên phần này **chưa chấm được**."))
    st.warning("Kết quả đo trên dữ liệu mô phỏng HI-Medium dài 14 ngày, một nhóm ngân hàng, bốn kỳ chồng lên nhau. Trong bộ này mỗi tài "
               "khoản giao dịch theo lịch tuần gần như cố định; dữ liệu thật biến động hơn, nên kết quả có thể khác.", icon="⚠️")
    ui.source_note("reports/anpi_integration/summary_confirm_as_of.json; giao thức khóa trước khi chạy: "
                   "reports/anpi_integration/PROTOCOL.md")
