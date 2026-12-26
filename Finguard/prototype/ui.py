"""Giao diện chung FINGUARD AI: chủ đề xanh navy cho phần mềm nghiệp vụ, định dạng biểu đồ, thành phần lặp lại."""

from __future__ import annotations

import streamlit as st

CYAN = "#4C9AFF"          # xanh nhấn chính (tên biến giữ để các trang cũ dùng tiếp)
NAVY = "#0A1322"
PANEL = "#111E32"
MUTED = "#93A5BC"
RED = "#E5484D"
ORANGE = "#F0803C"
AMBER = "#E2A336"
GREEN = "#3FB27F"
GREY = "#5B6F88"
LINE = "#22344D"
LEVEL_COLORS = {"critical": RED, "medium": AMBER, "low": GREEN}
SEQ = [CYAN, "#8E8CF0", AMBER, RED, GREEN, "#D977B8", "#7FA6C9"]

CSS = """
<style>
:root { --fg-accent:#4C9AFF; --fg-line:#22344D; --fg-panel:#111E32; --fg-muted:#93A5BC; --fg-text:#E3EAF3; }
.block-container { padding:3.4rem 1.6rem 3rem 1.6rem; max-width:1720px; }
[data-testid="stHeader"] { background:#0A1322; height:2.6rem; }
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap:.9rem; }
h1 { padding:0 !important; } h2,h3 { padding:.7rem 0 .1rem 0 !important; letter-spacing:-.005em; line-height:1.4 !important; }
/* Streamlit đặt lề dưới âm cho khối markdown; tiêu đề không có lề bù nên khối sau đè lên chữ */
[data-testid="stHeading"] [data-testid="stMarkdownContainer"] { margin-bottom:0 !important; }
/* thanh bên */
[data-testid="stSidebarNavItems"] { padding-top:.1rem; }
[data-testid="stSidebarNav"] a { padding:.1rem .55rem; min-height:0; margin:0; border-radius:4px; }
[data-testid="stSidebarNav"] a span { font-size:.92rem; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background:#1A3358; box-shadow:inset 3px 0 0 #4C9AFF; }
[data-testid="stNavSectionHeader"] { font-size:.7rem !important; letter-spacing:.09em; text-transform:uppercase; color:#7F93AC; margin-top:.35rem; }
[data-testid="stSidebar"] hr { margin:.6rem 0; }
[data-testid="stSidebarUserContent"] { padding-top:.6rem; }
/* chỉ số */
[data-testid="stMetric"] { background:#111E32; border:1px solid #22344D; border-radius:6px; padding:12px 16px; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { white-space:normal !important; overflow:visible !important; }
[data-testid="stMetricLabel"] p { color:#93A5BC; font-size:.86rem; line-height:1.45; }
[data-testid="stMetricValue"] { color:#F2F6FB; line-height:1.35; font-variant-numeric:tabular-nums; }
/* khối, tab, bảng */
[data-testid="stAlert"] > div { border-radius:6px; padding:.6rem .85rem; }
[data-testid="stExpander"] details { border-radius:6px; background:#0E1A2C; }
[data-testid="stForm"] { border-radius:6px; }
[data-testid="stTabs"] [role="tablist"] { gap:.2rem; border-bottom:1px solid #22344D; }
[data-testid="stTabs"] [role="tab"] { padding:.45rem .7rem; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { font-weight:600; color:#F2F6FB; }
[data-testid="stMarkdownContainer"]:has(> div[class^="fg-"]) { margin-bottom:0 !important; }
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] { color:#9FB0C6 !important; opacity:1 !important; }
[data-testid="stCaptionContainer"] { margin-bottom:-.3rem !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size:.8rem; }
/* đầu trang */
.fg-crumb { color:#7F93AC; font-size:.82rem; } .fg-crumb b { color:#C4D1E0; font-weight:500; }
.fg-title { font-size:26px; font-weight:650; color:#F5F8FC; line-height:1.25; margin:.1rem 0 .15rem 0; }
.fg-sub { color:#93A5BC; font-size:.93rem; line-height:1.55; max-width:1050px; }
.fg-user { display:flex; justify-content:flex-end; align-items:center; gap:.6rem; text-align:right; }
.fg-user .n { color:#E3EAF3; font-weight:600; font-size:.9rem; line-height:1.25; } .fg-user .r { color:#93A5BC; font-size:.78rem; }
.fg-ava { width:32px; height:32px; border-radius:50%; background:#1F4B8F; color:#fff; font-weight:600; font-size:.82rem;
  display:flex; align-items:center; justify-content:center; flex:0 0 auto; }
.fg-kicker { color:#7DB2FF; font-size:.8rem; font-weight:600; }
.fg-sec { font-size:16px; font-weight:600; color:#EAF0F7; line-height:1.4; margin:.1rem 0 .2rem 0; }
/* thẻ */
.fg-card { background:#111E32; border:1px solid #22344D; border-radius:6px; padding:14px 16px; height:100%; }
.fg-card h4 { margin:0 0 .45rem 0; padding:0; font-size:.98rem; line-height:1.4; color:#E3EAF3; }
.fg-card p { margin:0; color:#A3B4C9; font-size:.88rem; line-height:1.55; }
.fg-pill,.fg-badge { display:inline-block; padding:1px 8px; border-radius:4px; font-size:.8rem; font-weight:600; margin-right:6px;
  border:1px solid #2B4060; color:#C4D1E0; background:#16263D; white-space:nowrap; }
.fg-badge.critical { background:#3D1A21; border-color:#7A2C33; color:#FF9A9D; }
.fg-badge.medium { background:#362A12; border-color:#6E5420; color:#F3C567; }
.fg-badge.low { background:#12301F; border-color:#245C40; color:#7ED9AC; }
.fg-badge.info { background:#14294A; border-color:#28508C; color:#9CC4FF; }
.fg-src { color:#7F93AC; font-size:.8rem; line-height:1.55; }
/* chỉ số cảnh báo nhiều cấp */
.fg-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }
.fg-kpi { background:#111E32; border:1px solid #22344D; border-top:3px solid #3A5273; border-radius:6px; padding:11px 14px 12px; }
.fg-kpi .l { color:#93A5BC; font-size:.86rem; line-height:1.45; } .fg-kpi .v { color:#F2F6FB; font-size:24px; font-weight:600; line-height:1.45; font-variant-numeric:tabular-nums; }
.fg-kpi .s { color:#7F93AC; font-size:.8rem; line-height:1.45; }
.fg-kpi.critical { border-top-color:#E5484D; } .fg-kpi.medium { border-top-color:#E2A336; } .fg-kpi.accent { border-top-color:#4C9AFF; }
.fg-kpi.low { border-top-color:#3FB27F; }
/* bảng thuộc tính */
.fg-kv { display:grid; grid-template-columns:minmax(110px,38%) 1fr; row-gap:0; font-size:.92rem; }
.fg-kv > div { padding:7px 0; line-height:1.45; border-bottom:1px solid #1A2A40; overflow-wrap:anywhere; }
.fg-kv > div:nth-child(odd) { color:#93A5BC; padding-right:10px; } .fg-kv > div:nth-child(even) { color:#E3EAF3; }
.fg-score { height:6px; background:#1C2C42; border-radius:3px; overflow:hidden; margin-top:4px; } .fg-score i { display:block; height:100%; }
/* quy trình */
.fg-flow { display:flex; flex-wrap:nowrap; overflow-x:auto; gap:4px; align-items:stretch; padding:8px 4px 4px 0; margin:0 0 .3rem 0; }
.fg-step { flex:1 1 0; min-width:88px; background:#111E32; border:1px solid #22344D; border-radius:4px; padding:9px 9px 10px; position:relative; }
.fg-step .t { font-size:.86rem; font-weight:600; color:#C4D1E0; line-height:1.4; }
.fg-step .r { font-size:.76rem; color:#93A5BC; margin-top:6px; } .fg-step .r:has(.fg-lane:empty) { display:none; }
.fg-step .ai { font-size:.76rem; color:#7DB2FF; margin-top:6px; line-height:1.4; }
.fg-step .n { position:absolute; top:-8px; right:-4px; background:#3B82F6; color:#fff; font-weight:700; font-size:.76rem; border-radius:9px; padding:0 7px; }
.fg-step.done { border-color:#245C40; background:#0F2620; } .fg-step.done .t::before { content:"✓ "; color:#7ED9AC; }
.fg-step.cur { border:1px solid #4C9AFF; background:#16305A; } .fg-step.cur .t { color:#fff; }
.fg-step.skip { opacity:.4; }
.fg-arrow { align-self:center; color:#4A627F; font-size:.8rem; flex:0 0 auto; }
.fg-lane { display:inline-block; font-size:.74rem; font-weight:600; padding:0 6px; border-radius:4px; margin-right:4px; border:1px solid #2B4060; }
.fg-lane.branch { color:#B4B2FA; } .fg-lane.officer { color:#9CC4FF; } .fg-lane.lead { color:#F3C567; } .fg-lane.system { color:#7ED9AC; }
.fg-tag { display:inline-block; font-size:.76rem; font-weight:600; padding:1px 8px; border-radius:4px; background:#26284A; color:#C3C1FF; margin-left:8px; }
</style>
"""

LOGO = ("<svg xmlns='http://www.w3.org/2000/svg' width='220' height='40' viewBox='0 0 220 40'>"
        "<path d='M18 3 L32 8 V19 C32 28 26 34 18 37 C10 34 4 28 4 19 V8 Z' fill='#1F4B8F' stroke='#4C9AFF' stroke-width='1.6'/>"
        "<path d='M11.5 19.5 L16.3 24.3 L25 14.5' fill='none' stroke='#fff' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/>"
        "<text x='42' y='26' font-family='Segoe UI,Source Sans Pro,Arial,sans-serif' font-size='18' font-weight='700' fill='#F5F8FC' letter-spacing='.6'>FINGUARD AI</text></svg>")

# Nhóm điều hướng → dùng cho cả thanh bên và đường dẫn đầu trang
GROUPS = {
    "Giám sát": ["Overview Dashboard", "Alert Center", "Transaction Analysis"],
    "Nghiệp vụ AML": ["Quy trình nghiệp vụ", "Tiếp nhận hồ sơ", "Hồ sơ vụ việc", "Investigation Workspace", "Báo cáo STR"],
    "Phân tích mạng lưới": ["Fraud Network Intelligence", "Dự báo mạng lưới"],
    "AI & tối ưu": ["Explainable AI", "Phân bổ hồ sơ (QAPE)", "Model Insights", "Quantum Optimization",
                  "Nghiên cứu DAQC"],
    "Quản trị": ["Quản trị & nhật ký", "Data & Checkpoints"],
}


def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str, kicker: str | None = None) -> None:
    """Đầu trang chung: đường dẫn, tên trang, mô tả và người đang đăng nhập (vai trò demo)."""
    import html

    group = next((g for g, names in GROUPS.items() if any(title.startswith(n) for n in names)), kicker or "FinGuard AI")
    left, right = st.columns([4, 1.1], vertical_alignment="center")
    left.markdown(f'<div class="fg-crumb">{html.escape(group)} / <b>{html.escape(title)}</b></div>', unsafe_allow_html=True)
    left.title(title, anchor=False)
    left.caption(subtitle)
    who = st.session_state.get("fg_who")
    if who:
        initials = "".join(w[0] for w in who[0].split()[:2]).upper()
        right.markdown(f'<div class="fg-user"><div><div class="n">{html.escape(who[0])}</div><div class="r">{html.escape(who[1])}'
                       f'<br>Môi trường demo</div></div><div class="fg-ava">{html.escape(initials)}</div></div>', unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    st.markdown(f'<div class="fg-sec">{title}</div>' + (f'<div class="fg-src">{note}</div>' if note else ""), unsafe_allow_html=True)


def badge(text: str, kind: str = "") -> str:
    import html

    return f'<span class="fg-badge {kind}">{html.escape(str(text))}</span>'


def kpis(items: list[tuple]) -> None:
    """Dải chỉ số: (nhãn, giá trị, ghi chú, kiểu viền 'critical'|'medium'|'low'|'accent'|'')."""
    import html

    st.markdown('<div class="fg-kpis">' + "".join(
        f'<div class="fg-kpi {k}"><div class="l">{html.escape(str(a))}</div><div class="v">{html.escape(str(v))}</div>'
        f'<div class="s">{html.escape(str(n))}</div></div>' for a, v, n, k in items) + "</div>", unsafe_allow_html=True)


def kv(rows: dict) -> str:
    """Bảng thuộc tính hai cột. Giá trị bắt đầu bằng '<span class="fg-badge' được giữ nguyên là HTML."""
    import html

    cell = lambda v: str(v) if str(v).startswith('<span class="fg-badge') else html.escape(str(v))  # noqa: E731
    return '<div class="fg-kv">' + "".join(f"<div>{html.escape(k)}</div><div>{cell(v)}</div>" for k, v in rows.items()) + "</div>"


def level_text(col):
    """Styler: tô chữ cột mức rủi ro / trạng thái theo nghĩa."""
    tone = {"Chặn ngay": "#FF9A9D", "Cần xác minh": "#F3C567", "Bình thường": "#7ED9AC", "Khẩn": "#FF9A9D", "Cao": "#F7A775",
            "Trung bình": "#F3C567", "Quá hạn": "#FF9A9D", "Mới": "#9CC4FF"}
    return [f"color:{tone[v]};font-weight:600" if v in tone else "" for v in col]


def arrows(fig, pairs, pos, colors, width: float = 1.4, limit: int = 140):
    """Vẽ mũi tên chỉ chiều tiền cho đồ thị liên kết (bỏ qua khi quá nhiều cạnh để hình không rối)."""
    pairs = list(pairs)
    if len(pairs) > limit:
        return fig
    for (a, b), color in zip(pairs, colors):
        if a != b and a in pos and b in pos:
            fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=width, arrowcolor=color, standoff=9, startstandoff=7, text="")
    return fig


def activity(times, alert_mask, height: int = 130):
    """Dải thời gian dưới đồ thị: số giao dịch mỗi giờ, tách giao dịch bị cảnh báo."""
    import pandas as pd
    import plotly.graph_objects as go

    d = pd.DataFrame({"t": pd.to_datetime(pd.Series(list(times))).dt.floor("h"), "a": list(alert_mask)})
    fig = go.Figure()
    for flag, name, color in ((False, "Bình thường", GREY), (True, "Bị cảnh báo", RED)):
        c = d[d["a"] == flag].groupby("t").size()
        fig.add_trace(go.Bar(x=c.index, y=c.values, name=name, marker_color=color))
    fig.update_layout(barmode="stack", bargap=.15, yaxis_title="GD / giờ")
    style(fig, height)
    return fig.update_layout(margin=dict(l=8, r=8, t=6, b=4), legend=dict(orientation="h", y=1.25, x=1, xanchor="right"))


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="fg-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def source_note(text: str) -> None:
    st.markdown(f'<div class="fg-src">Nguồn số liệu: {text}</div>', unsafe_allow_html=True)


def flow_html(steps: list[dict], states: list[str] | None = None, counts: list[int] | None = None,
              show_ai: bool = True) -> str:
    """Chuỗi bước quy trình dạng thẻ nối mũi tên (tự xuống dòng trên màn hình hẹp).
    states: 'done' | 'cur' | 'skip' | '' cho từng bước; counts: số hồ sơ đang ở bước đó."""
    import html

    parts = []
    for i, s in enumerate(steps):
        cls = states[i] if states else ""
        badge = f'<span class="n">{counts[i]}</span>' if counts and counts[i] else ""
        ai = f'<div class="ai">◆ {html.escape(s["ai"])}</div>' if show_ai else ""
        parts.append(f'<div class="fg-step {cls}">{badge}<div class="t">{html.escape(s["name"])}</div>'
                     f'<div class="r"><span class="fg-lane {s["role"]}">{html.escape(s["role_name"])}</span></div>'
                     f'{ai}</div>')
        if i < len(steps) - 1:
            parts.append('<div class="fg-arrow">➜</div>')
    return '<div class="fg-flow">' + "".join(parts) + "</div>"


def style(fig, height: int = 340, legend: bool = True):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=8, r=8, t=20, b=8), showlegend=legend,
                      font=dict(color="#B4C3D6", size=12), colorway=SEQ, hoverlabel=dict(bgcolor="#16263D", bordercolor=LINE),
                      legend=dict(orientation="h", y=-0.18, title_text=""))
    fig.update_xaxes(gridcolor="#1A2A40", zerolinecolor="#1A2A40")
    fig.update_yaxes(gridcolor="#1A2A40", zerolinecolor="#1A2A40")
    return fig
