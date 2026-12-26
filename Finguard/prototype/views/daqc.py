import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import daqc
import ui

VIOLET = "#A78BFA"

ui.header("Nghiên cứu DAQC", "Deep AI–Quantum Collaboration: khi có nhiều ứng viên mà nguồn lực điều tra có hạn, nên ưu tiên tổ hợp "
          "nào? AI đưa ra ứng viên, thuật toán lượng tử QAOA chọn tổ hợp.")
if not daqc.available():
    st.error("Thiếu tệp kết quả prototype/bundle/daqc/results.json.")
    st.stop()
r = daqc.results()
hs, sw = r["hi_small"], r["sweep"]


def rate(loop: str, solver: str) -> list[float]:
    return [100 * v / sw["problems"] for v in sw[loop][solver]]


st.info("Kết quả nghiên cứu trên bộ mô phỏng lượng tử, **chưa** có lợi thế lượng tử. DAQC **không** đi vào điểm rủi ro, **không** tạo "
        "cảnh báo và **không** phân công hồ sơ.", icon="🔬")
ui.kpis([("QAOA đạt nghiệm tối ưu", "{}/{}".format(*hs["qaoa_optimal"]), f"lần chạy trên HI-Small, N = {hs['n']}", "accent"),
         ("Lời giải hợp lệ", "{}/{}".format(*hs["valid"]), "lần chạy, tính trên mọi bộ giải", "accent"),
         ("Chọn cụm, 10 biến", "94,3%", "QAOA ra đúng nghiệm tối ưu của bài toán chọn; chỉ xếp hạng AI: 20%", "accent"),
         ("Dự báo liên kết mới", "0%", "chưa trúng liên kết nào trên HI-Small", "medium")])

tab_why, tab_how, tab_res, tab_lim = st.tabs(["Vì sao cần chọn tổ hợp", "Hai vòng AI và lượng tử", "Kết quả", "Giới hạn và kiểm định"])

with tab_why:
    st.markdown("**Lấy những tài khoản điểm cao nhất chưa chắc được nhóm tốt nhất.** Nếu chúng cùng thuộc một cụm, chuyên viên sẽ "
                "điều tra trùng lặp. Thử đổi hai tham số để thấy khác biệt.")
    c1, c2 = st.columns(2)
    k = c1.slider("Số tài khoản điều tra được", 2, 6, 4)
    w = c2.slider("Mức phạt trùng lặp", 0.0, 1.0, .6, step=.1)
    score, overlap, pos = daqc.example()
    top, best = tuple(range(k)), daqc.best_group(score, overlap, k, w)
    for col, name, pick, color in zip(st.columns(2), ("Chỉ xếp hạng AI", "Tổ hợp tối ưu"), (top, best), (ui.AMBER, VIOLET)):
        with col, st.container(border=True):
            a, b = st.columns([1.6, 1])
            a.markdown(f"**{name}**")
            b.markdown(f"Giá trị nhóm: **{daqc.value(pick, score, overlap, w):.2f}**".replace(".", ","))
            fig = go.Figure()
            for i in range(10):
                for j in range(i):
                    if overlap[i, j] > .5:
                        fig.add_trace(go.Scatter(x=pos[[i, j], 0], y=pos[[i, j], 1], mode="lines", hoverinfo="skip",
                                                 line=dict(color="#33496A", width=1.5)))
            on = [i in pick for i in range(10)]
            fig.add_trace(go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=[f"{s:.2f}".replace(".", ",") for s in score],
                                     textposition="top center", hoverinfo="skip",
                                     marker=dict(size=[24 if o else 13 for o in on], color=[color if o else ui.GREY for o in on])))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False, scaleanchor="x")
            st.plotly_chart(ui.style(fig, 300, legend=False), use_container_width=True, key=f"ex_{name}")
    st.caption(f"Ví dụ minh họa với 10 tài khoản giả định, không phải kết quả đo. Nghiệm tối ưu ở đây tìm bằng vét cạn "
               f"{math.comb(10, k)} tổ hợp; số tổ hợp tăng rất nhanh khi có nhiều tài khoản.")

with tab_how:
    left, right = st.columns(2)
    with left, st.container(border=True):
        ui.section("Vòng 1 · Chọn cụm tài khoản")
        st.markdown("1. **AI** chấm điểm tài khoản\n2. Đưa bài toán về dạng QUBO\n3. **QAOA** chọn cụm\n4. Kiểm tra ràng buộc, trả về cụm cần ưu tiên")
    with right, st.container(border=True):
        ui.section("Vòng 2 · Dự báo, chọn, mô phỏng")
        st.markdown("1. **AI** dự báo liên kết sắp hình thành\n2. **QAOA** chọn tổ hợp liên kết đáng chú ý\n3. Dựng kịch bản giả định, luôn gắn nhãn mô phỏng\n"
                    "4. **AI** đánh giá mức hợp lý rồi phản hồi về bước 1")
    with st.expander("Dạng QUBO tổng quát"):
        st.latex(r"\min_{x\in\{0,1\}^n}\ -\sum_i s_i x_i + \lambda \sum_{i<j} o_{ij}\,x_i x_j + \mu\Big(\sum_i x_i - K\Big)^2")
        st.caption("s: điểm của AI; o: mức trùng lặp; K: số lượng cần chọn; λ, μ: hệ số phạt. Dạng khái quát để giải thích, hệ số "
                   "cụ thể nằm trong cấu hình nghiên cứu.")
    st.caption("Khác với trang Quantum Optimization: QAPE chọn cảnh báo cho vừa quỹ giờ của ca trực, DAQC chọn cụm tài khoản và liên kết.")

with tab_res:
    st.markdown("**QAOA mạnh ở bài toán nhỏ và yếu dần khi bài toán lớn lên.** Tỷ lệ ra đúng tổ hợp tối ưu, "
                f"{sw['problems']} bài toán dữ liệu tổng hợp ở mỗi kích thước.")
    tone = {"Exact cổ điển": "#7FA6C9", "QAOA": VIOLET, "Ủ mô phỏng": ui.GREEN, "Tham lam": ui.AMBER, "Chỉ xếp hạng AI": "#D977B8"}
    for col, key, name in zip(st.columns(2), ("loop1", "loop2"), ("Vòng 1 · chọn cụm tài khoản", "Vòng 2 · chọn liên kết")):
        with col:
            ui.section(name)
            fig = go.Figure()
            for s, color in tone.items():
                fig.add_trace(go.Scatter(x=[f"N = {n}" for n in sw[key]["n"]], y=rate(key, s), name=s, mode="lines+markers",
                                         line=dict(color=color, width=4 if s == "QAOA" else 2), marker=dict(size=9 if s == "QAOA" else 6),
                                         hovertemplate="%{y:.1f}%"))
            fig.update_yaxes(range=[0, 106], ticksuffix="%")
            st.plotly_chart(ui.style(fig, 330), use_container_width=True, key=key)
    st.caption("Đếm trực tiếp từ tệp kết quả gốc của thử nghiệm DAQC. N là kích thước đăng ký trước; QAOA chạy một lượt, không phản hồi.")
    ui.section("So sánh bộ giải trên AMLWorld HI-Small", f"{hs['transactions']:,} giao dịch mô phỏng, {hs['cutoffs']} mốc cắt, N = 8".replace(",", ".", 1))
    st.dataframe(pd.DataFrame([{"Bộ giải": s["name"], "Số lần chạy": s["runs"], "Hợp lệ": s["valid"], "Đạt tối ưu": s["optimal"],
                                "Tỷ lệ đạt tối ưu": 100 * s["optimal"] / s["runs"]} for s in hs["solvers"]]),
                 hide_index=True, use_container_width=True,
                 column_config={"Tỷ lệ đạt tối ưu": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
    st.caption("Ở N = 8, các bộ giải cổ điển cũng đạt tối ưu. Kết quả 33/33 gộp thêm nhóm thử nghiệm đăng ký trước đến N = 12. "
               "Số liệu bảng này chép từ báo cáo DAQC.")

with tab_lim:
    t = hs["median_seconds"]
    st.markdown(f"""
- **Chưa nhanh hơn cổ điển.** QAOA mất trung vị {str(t['qaoa']).replace('.', ',')} giây, bộ giải exact {str(t['exact']).replace('.', ',')} giây và ra cùng nghiệm.
- **Giảm khi bài toán lớn.** Ở vòng 1, tỷ lệ tối ưu của QAOA từ 94,3% (N = 10) còn 42,9% (N = 14). Ở vòng 2, tham lam và ủ mô phỏng tốt hơn QAOA.
- **Tối ưu đúng chưa có nghĩa là tìm đúng tài khoản.** So với nhãn thật, tối ưu hóa chưa tốt hơn cách chỉ dùng xếp hạng của AI (H5 không đạt ở cả 6 ô).
- **Dự báo liên kết còn yếu.** Chưa trúng liên kết nào trong 1–2 ngày sau mốc cắt trên HI-Small; tối ưu tốt không bù được dự báo yếu.
- **Chưa chạy phần cứng lượng tử.** Toàn bộ chạy trên bộ mô phỏng {r['simulator']}.
- **Chưa có dữ liệu ngân hàng.** HI-Small là dữ liệu mô phỏng công khai của IBM.""")
    h = r["hypotheses"]
    passed = sum(sum(x[2]) for x in h["rows"])
    ui.section(f"Giả thuyết đăng ký trước: đạt {passed}/{len(h['rows']) * len(h['cells'])}",
               "Tiêu chí được khóa trước khi chạy. Công bố cả giả thuyết không đạt.")
    table = pd.DataFrame([[a, b, *("Đạt" if v else "Không đạt" for v in c)] for a, b, c in h["rows"]],
                         columns=["Mã", "Giả thuyết", *h["cells"]])
    st.dataframe(table.style.map(lambda v: {"Đạt": "color:#7ED9AC;font-weight:600", "Không đạt": "color:#93A5BC"}.get(v, "")),
                 hide_index=True, use_container_width=True)
    st.caption("H4a (bộ chọn tự học so với luôn dùng bộ giải exact) chỉ đánh giá theo từng vòng và **không đạt** ở cả hai vòng, nên không nằm trong "
               "36 ô trên. H4b đạt chủ yếu vì bộ chọn thường dùng thuật toán cổ điển, không phải nhờ lượng tử.")
    ui.source_note(r["source"] + ". Mã nghiên cứu anpi-daqc của bên thứ ba, chạy riêng; web chỉ đọc kết quả.")
