"""FINGUARD AI — Intelligent Transaction Risk Management (prototype vòng 2, AI-Quantum Challenge 2026).

Ứng dụng cho người dùng cuối, chạy trên các mô hình ĐÃ HUẤN LUYỆN của dự án (không train lại):
  * GBDT M2s — 42 đặc trưng (18 gốc strict + 10 kịch bản + 14 mạng lưới), prototype/bundle/models/gbdt_m2s_hi_medium.joblib
  * Điểm hệ thống = phân vị điểm M2s; giải thích bằng SHAP TreeExplainer
  * DRRE R7 và GBDT 28 (M0, mô hình web cũ) chỉ giữ để tham khảo
  * QAPE — phân bổ ca trực bằng Greedy / ILP / QUBO (ủ mô phỏng, QAOA)
Dữ liệu trình diễn: AMLWorld HI-Medium (IBM), tập val; tập test chưa chạm.

Chạy (từ thư mục gốc repo):  streamlit run Finguard/prototype/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="FINGUARD AI | Risk Intelligence", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

import core  # noqa: E402
import ui  # noqa: E402

ui.setup()
if not core.SAMPLE_PATH.exists():
    st.error("Thiếu gói dữ liệu/mô hình prototype/bundle/. Dựng lại: "
             "`python -X utf8 Finguard/scripts/build_prototype_bundle.py`")
    st.stop()

with st.sidebar:
    st.markdown('<div class="fg-brand">FINGUARD AI</div>'
                '<div class="fg-tagline">Intelligent Transaction Risk Management</div>', unsafe_allow_html=True)
    st.divider()
    import cases  # noqa: E402

    svc = cases.service()
    people = [u for u in svc.users() if u["role"] != "system" and u["active"]]
    ids = [u["user_id"] for u in people]
    if st.session_state.get("user") not in ids:
        st.session_state["user"] = cases.DEFAULT_USER if cases.DEFAULT_USER in ids else ids[0]
    st.selectbox("Đăng nhập (demo)", ids, key="user",
                 format_func=lambda u: f"{cases.user_label(svc, u)} · {svc.cfg['roles'][svc.role(u)].split(' — ')[0]}",
                 help="Quyền kiểm ở tầng xử lý (CaseService): mỗi bước chỉ đúng vai trò mới làm được; người kết luận, "
                      "người rà soát và người phê duyệt phải khác nhau; AI không được phê duyệt.")
    mine = sum(bool(svc.available_actions(st.session_state["user"], c["case_id"]))
               for c in svc.list_cases(st.session_state["user"]))
    st.caption(f"📥 {mine} hồ sơ đang chờ bạn xử lý.")
    st.divider()
    w = core.results()["window"]
    st.markdown("**Workspace**")
    st.caption(f"Dữ liệu: AMLWorld HI-Medium (IBM) · tập **validation** · {w[0][11:16]}–{w[1][11:16]} "
               "13/09/2022 · 233.762 giao dịch thật đã chấm điểm.")
    st.caption("Mô hình: GBDT M2s, 42 đặc trưng (kiểm định trên test: PR-AUC 0,523 ± 0,005) · giải thích SHAP · QAPE.")
    st.divider()
    st.caption("● DEMO ENVIRONMENT — dữ liệu mô phỏng công khai của IBM, không chứa khách hàng thật.")
    st.caption("Kết quả chỉ hỗ trợ rà soát. Quyết định chặn / báo cáo giao dịch đáng ngờ do chuyên viên đưa ra.")

pages = {
    "Giám sát": [
        st.Page("views/overview.py", title="Overview Dashboard", icon="📊", default=True),
        st.Page("views/alert_center.py", title="Alert Center", icon="🚨"),
        st.Page("views/transaction_analysis.py", title="Transaction Analysis", icon="🔎"),
    ],
    "Nghiệp vụ PCRT": [
        st.Page("views/workflow.py", title="Quy trình nghiệp vụ", icon="🧭"),
        st.Page("views/intake.py", title="Tiếp nhận hồ sơ", icon="📨"),
        st.Page("views/case_workspace.py", title="Hồ sơ vụ việc", icon="📁"),
        st.Page("views/investigation.py", title="Investigation Workspace", icon="🕵️"),
        st.Page("views/str_reports.py", title="Báo cáo STR", icon="📝"),
        st.Page("views/case_allocation.py", title="Phân bổ hồ sơ (QAPE)", icon="🗓️"),
        st.Page("views/admin.py", title="Quản trị & nhật ký", icon="🛡️"),
    ],
    "Phân tích & mô hình": [
        st.Page("views/network.py", title="Fraud Network Intelligence", icon="🕸️"),
        st.Page("views/network_forecast.py", title="Dự báo mạng lưới", icon="🔭"),
        st.Page("views/explainable_ai.py", title="Explainable AI", icon="🧠"),
        st.Page("views/model_insights.py", title="Model Insights", icon="📈"),
        st.Page("views/quantum.py", title="Quantum Optimization", icon="⚛️"),
        st.Page("views/resources.py", title="Data & Checkpoints", icon="📦"),
    ],
}
st.navigation(pages, position="sidebar").run()
