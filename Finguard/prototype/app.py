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

st.logo(ui.LOGO, size="large")
with st.sidebar:
    import cases  # noqa: E402

    svc = cases.service()
    people = [u for u in svc.users() if u["role"] != "system" and u["active"]]
    ids = [u["user_id"] for u in people]
    if st.session_state.get("user", ids[0]) not in ids:
        del st.session_state["user"]
    # Mặc định đặt bằng index, không gán session_state: bấm menu khi trang đang tải sẽ ngắt lượt chạy đầu,
    # trình duyệt mất giá trị đã gán và lấy vai đầu danh sách (quản trị hệ thống)
    st.selectbox("Đăng nhập (demo)", ids, key="user", index=ids.index(cases.DEFAULT_USER) if cases.DEFAULT_USER in ids else 0,
                 format_func=lambda u: f"{cases.user_label(svc, u)} · {svc.cfg['roles'][svc.role(u)].split(' — ')[0]}",
                 help="Quyền kiểm ở tầng xử lý (CaseService): mỗi bước chỉ đúng vai trò mới làm được; người kết luận, "
                      "người rà soát và người phê duyệt phải khác nhau; AI không được phê duyệt.")
    me = st.session_state["user"]
    st.session_state["fg_who"] = (cases.user_label(svc, me), svc.cfg["roles"][svc.role(me)].split(" — ")[0])
    mine = sum(bool(svc.available_actions(st.session_state["user"], c["case_id"]))
               for c in svc.list_cases(st.session_state["user"]))
    st.caption(f"{mine} hồ sơ đang chờ bạn xử lý.")
    st.divider()
    w = core.results()["window"]
    st.markdown("**Workspace**")
    st.caption(f"Dữ liệu: AMLWorld HI-Medium (IBM) · tập **validation** · {w[0][11:16]}–{w[1][11:16]} "
               "13/09/2022 · 233.762 giao dịch (mô phỏng) đã chấm điểm.")
    st.caption("Mô hình: GBDT M2s, 42 đặc trưng (kiểm định trên test: PR-AUC 0,523 ± 0,005) · giải thích SHAP · QAPE.")
    st.divider()
    st.caption("Môi trường demo: dữ liệu mô phỏng công khai của IBM, không chứa khách hàng thật.")
    st.caption("Kết quả chỉ hỗ trợ rà soát. Quyết định chặn / báo cáo giao dịch đáng ngờ do chuyên viên đưa ra.")

FILES = {
    "Overview Dashboard": ("overview", "dashboard"), "Alert Center": ("alert_center", "notifications"),
    "Transaction Analysis": ("transaction_analysis", "receipt_long"),
    "Quy trình nghiệp vụ": ("workflow", "account_tree"), "Tiếp nhận hồ sơ": ("intake", "move_to_inbox"),
    "Hồ sơ vụ việc": ("case_workspace", "folder_open"), "Investigation Workspace": ("investigation", "travel_explore"),
    "Báo cáo STR": ("str_reports", "description"), "Fraud Network Intelligence": ("network", "hub"),
    "Dự báo mạng lưới": ("network_forecast", "online_prediction"), "Explainable AI": ("explainable_ai", "psychology"),
    "Phân bổ hồ sơ (QAPE)": ("case_allocation", "assignment_ind"), "Model Insights": ("model_insights", "monitoring"),
    "Quantum Optimization": ("quantum", "tune"), "Nghiên cứu DAQC": ("daqc", "science"),
    "Quản trị & nhật ký": ("admin", "admin_panel_settings"),
    "Data & Checkpoints": ("resources", "database"),
}
pages = {group: [st.Page(f"views/{FILES[t][0]}.py", title=t, icon=f":material/{FILES[t][1]}:", default=t == "Overview Dashboard")
                 for t in titles] for group, titles in ui.GROUPS.items()}
st.navigation(pages, position="sidebar", expanded=True).run()
