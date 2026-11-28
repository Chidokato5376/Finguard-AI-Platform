"""Giao diện chung FINGUARD AI: chủ đề Dark Navy / Cyan, định dạng biểu đồ, thành phần lặp lại."""

from __future__ import annotations

import streamlit as st

CYAN = "#22D3EE"
NAVY = "#07111F"
PANEL = "#0E1B2D"
MUTED = "#91A4BA"
RED = "#FB7185"
AMBER = "#FBBF24"
GREEN = "#34D399"
LEVEL_COLORS = {"critical": RED, "medium": AMBER, "low": GREEN}
SEQ = [CYAN, "#818CF8", AMBER, RED, GREEN, "#F472B6", "#A3E635"]

CSS = """
<style>
:root { --fg-cyan:#22D3EE; --fg-muted:#91A4BA; --fg-panel:#0E1B2D; }
.stApp { background: radial-gradient(ellipse at 75% -15%, #102944 0%, #07111F 50%); }
[data-testid="stSidebar"] { background:#091626; border-right:1px solid #1B3048; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#C5D3E1; }
.block-container { padding-top:1.4rem; max-width:1500px; }
h1,h2,h3 { letter-spacing:-.02em; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#102238,#0B1828); border:1px solid #1B354F;
  padding:16px 18px; border-radius:14px; }
[data-testid="stMetricLabel"] { color:#9DB2C8; }
[data-testid="stMetricValue"] { color:#F1F7FC; }
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid #1B354F; border-radius:12px; }
.fg-brand { font-size:1.35rem; font-weight:800; letter-spacing:.14em; color:#F4FAFF; }
.fg-tagline { color:#91A4BA; font-size:.78rem; margin-top:-.2rem; }
.fg-kicker { color:#22D3EE; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.fg-card { background:linear-gradient(145deg,#102238,#0B1828); border:1px solid #1B354F; border-radius:14px;
  padding:16px 18px; height:100%; }
.fg-card h4 { margin:0 0 .35rem 0; font-size:.95rem; color:#E6F0FA; }
.fg-card p { margin:0; color:#9DB2C8; font-size:.86rem; line-height:1.45; }
.fg-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:700;
  border:1px solid #1B354F; margin-right:6px; }
.fg-src { color:#6F86A0; font-size:.75rem; }
.fg-flow { display:flex; flex-wrap:nowrap; overflow-x:auto; gap:5px; align-items:stretch; padding:9px 6px 6px 0; margin:0 0 .4rem 0; }
.fg-step { flex:1 1 0; min-width:96px; background:linear-gradient(145deg,#102238,#0B1828);
  border:1px solid #1B354F; border-radius:12px; padding:9px 10px; position:relative; }
.fg-step .t { font-size:.8rem; font-weight:700; color:#E6F0FA; line-height:1.25; }
.fg-step .r { font-size:.68rem; color:#91A4BA; margin-top:3px; }
.fg-step .ai { font-size:.68rem; color:#22D3EE; margin-top:5px; line-height:1.25; }
.fg-step .n { position:absolute; top:-8px; right:-6px; background:#22D3EE; color:#07111F; font-weight:800;
  font-size:.7rem; border-radius:999px; padding:1px 7px; }
.fg-step.done { border-color:#1F6F5A; background:linear-gradient(145deg,#0F2A2A,#0B1F22); }
.fg-step.done .t::before { content:"✓ "; color:#34D399; }
.fg-step.cur { border:2px solid #22D3EE; box-shadow:0 0 0 3px rgba(34,211,238,.12); }
.fg-step.skip { opacity:.4; }
.fg-arrow { align-self:center; color:#3B5A7A; font-size:.85rem; flex:0 0 auto; }
.fg-lane { display:inline-block; font-size:.68rem; font-weight:700; padding:1px 8px; border-radius:999px;
  margin-right:4px; border:1px solid #1B354F; }
.fg-lane.branch { color:#A5B4FC; } .fg-lane.officer { color:#22D3EE; } .fg-lane.lead { color:#FBBF24; }
.fg-lane.system { color:#34D399; }
.fg-tag { display:inline-block; font-size:.68rem; font-weight:700; padding:1px 8px; border-radius:6px;
  background:#2A2140; color:#F0ABFC; margin-left:6px; }
</style>
"""


def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str, kicker: str = "Financial Risk Intelligence Platform") -> None:
    st.markdown(f'<div class="fg-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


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
                      height=height, margin=dict(l=8, r=8, t=28, b=8), showlegend=legend,
                      font=dict(color="#C5D3E1"), legend=dict(orientation="h", y=-0.18, title_text=""))
    fig.update_xaxes(gridcolor="#16283D", zerolinecolor="#16283D")
    fig.update_yaxes(gridcolor="#16283D", zerolinecolor="#16283D")
    return fig
