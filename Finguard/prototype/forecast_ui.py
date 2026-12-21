"""Khối hiển thị "nếu phong toả tài khoản này", dùng chung cho trang Dự báo mạng lưới và Hồ sơ vụ việc. Chỉ đọc."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import forecast as fc
import ui

SHOWN = 12


def freeze_panel(account: str, key: str, compact: bool = False) -> None:
    """``compact``: dùng ở cột hẹp, ba con số viết thành câu thay vì ba ô."""
    info, r = fc.simulation(), fc.freeze_row(account)
    start, end = pd.Timestamp(info["as_of"]), pd.Timestamp(info["until"])
    if r is None:
        st.info("Chưa có kịch bản cho tài khoản này: nó chưa có đối tác nhận tiền nào trước ngày lập kịch bản, hoặc không dính "
                "cảnh báo trong khung dữ liệu trên web.")
        return
    level, text = fc.freeze_verdict(r)
    if compact:
        st.markdown(f"Sẽ chặn khoảng **{core.fmt_num(r.blocked_point)} giao dịch** (mô phỏng: {int(r.lo)}–{int(r.hi)}), ảnh hưởng "
                    f"**{int(r.partners_hit)}/{int(r.partners)} đối tác**.")
    else:
        _metrics(r, info["scenarios"])
    {"clear": st.success, "unclear": st.warning, "none": st.info}[level](text)
    _chart(fc.freeze_partners(account), key)
    st.caption(f"**Mô phỏng**, cho 3 ngày từ {start:%d/%m %H:%M} đến {end:%d/%m %H:%M}; biểu đồ đếm theo đúng các ngày đó của tuần trước. Giả định tài khoản không gửi được tiền và không ai "
               "đổi cách gửi; thực tế người bị phong toả có thể chuyển sang tài khoản khác. Không tính dây chuyền sang tài khoản "
               "thứ ba. Đây không phải đề xuất phong toả: quyết định thuộc về người có thẩm quyền.")


def _metrics(r, scenarios: int) -> None:
    m = st.columns(3)
    m[0].metric("Giao dịch sẽ bị chặn", core.fmt_num(r.blocked_point),
                help="Số giao dịch tài khoản gửi trong đúng các ngày này của tuần trước. Ở lần kiểm định, cách đếm này sát thực tế "
                     "hơn mô phỏng.")
    m[1].metric("Khoảng mô phỏng", f"{int(r.lo)}–{int(r.hi)}",
                help=f"80% của {scenarios} kịch bản ANPI nằm trong khoảng này.")
    m[2].metric("Đối tác bị ảnh hưởng", f"{int(r.partners_hit)}/{int(r.partners)}", help="Đối tác có nhận tiền từ tài khoản này "
                "trong các ngày đó, trên tổng số đối tác đã biết.")


def _chart(p: pd.DataFrame, key: str) -> None:
    if len(p):
        top = p.head(SHOWN).iloc[::-1]
        fig = go.Figure()
        for col, name, color in (("rest", "Vẫn nhận từ nơi khác", ui.CYAN), ("sent", "Mất nếu phong toả", ui.AMBER)):
            fig.add_trace(go.Bar(y=top["partner"], x=top[col], name=name, orientation="h", marker_color=color,
                                 marker_line=dict(width=1, color=ui.NAVY), hovertemplate="%{y}<br>" + name + ": %{x} giao dịch<extra></extra>"))
        ui.style(fig, 150 + 26 * len(top)).update_layout(
            barmode="stack", margin=dict(t=56), legend=dict(traceorder="normal", x=0, y=1.02, yanchor="bottom"))
        fig.update_xaxes(title="Số giao dịch nhận", rangemode="tozero", tickformat="d")
        st.plotly_chart(fig, use_container_width=True, key=f"frz_{key}")
        with st.expander("Bảng từng đối tác"):
            st.dataframe(pd.DataFrame({"Đối tác": p["partner"], "Đang nhận": p["received"], "Từ tài khoản này": p["sent"],
                                       "Còn lại nếu phong toả": p["rest"]}), hide_index=True, use_container_width=True)
