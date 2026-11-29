import pandas as pd
import streamlit as st

import cases as C
import str_ui
import ui

svc, strs, user = C.service(), C.str_service(), C.current_user()
cfg = strs.cfg
ui.header("Báo cáo STR",
          "Bản nháp báo cáo giao dịch đáng ngờ tổng hợp từ hồ sơ (11 nhóm thông tin), đánh dấu trường thiếu thay vì tự điền; "
          "đi qua cán bộ lập → rà soát → phê duyệt; mỗi lần sửa là một phiên bản. Trạng thái «đã nộp» là MÔ PHỎNG — "
          "hệ thống không gửi gì tới NHNN.",
          kicker="STR Reporting")

reports = strs.list_reports(user)
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)
c1.metric("Báo cáo bạn xem được", len(reports))
c2.metric("Đang soạn / duyệt", sum(r["status"] in ("DRAFT", "UNDER_REVIEW", "PENDING_APPROVAL") for r in reports))
c3.metric("Chờ bạn xử lý", sum(bool(strs.available_actions(user, r["report_id"])) for r in reports))
c4.metric("Đã nộp (mô phỏng)", sum(r["status"] in ("SUBMITTED_SIM", "ARCHIVED") for r in reports))

waiting = [c for c in svc.list_cases(user) if c["status"] == "STR_DRAFTING" and not strs.report_of_case(c["case_id"])]
if waiting:
    st.info("Hồ sơ đang «Đang lập STR» chưa có bản nháp: " + ", ".join(c["case_id"] for c in waiting)
            + " — cán bộ được phân công tạo bản nháp ở dưới.")

if not reports and not waiting:
    st.info("Chưa có báo cáo nào. Bản nháp được tạo khi hồ sơ có kết luận STR đã được phê duyệt và chuyển sang «Đang lập STR» "
            "(trang **Hồ sơ vụ việc**).")
    st.stop()

if reports:
    st.dataframe(pd.DataFrame([{
        "Mã báo cáo": r["report_id"], "Hồ sơ": r["case_id"], "Tiêu đề hồ sơ": r["title"], "Trạng thái": r["status_label"],
        "Phiên bản": f"v{r['current_version']}", "Cập nhật": r["updated_at"].replace("T", " "),
        "Mã nộp (mô phỏng)": r["submitted_ref"] or ""} for r in reports]), hide_index=True, use_container_width=True)

options = [r["case_id"] for r in reports] + [c["case_id"] for c in waiting]
label = {r["case_id"]: f"{r['report_id']} · {r['case_id']} · {r['status_label']}" for r in reports}
label.update({c["case_id"]: f"(chưa có bản nháp) · {c['case_id']} · {c['title']}" for c in waiting})
cid = st.selectbox("Mở báo cáo", options, format_func=lambda c: label[c])
st.divider()
str_ui.render(cid, key=f"strp_{cid}")
