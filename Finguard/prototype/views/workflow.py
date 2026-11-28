import pandas as pd
import streamlit as st

import cases as C
import ui

ui.header("Quy trình nghiệp vụ PCRT",
          "Bốn nguồn phát sinh vụ việc phòng, chống rửa tiền cùng đổ về một hồ sơ chung. FinGuard AI hỗ trợ ở từng "
          "bước (◆), còn quyết định cuối cùng luôn do cán bộ và lãnh đạo PCRT đưa ra.",
          kicker="Anti-Money Laundering Operations")

store = C.get_store()
items = list(store["items"].values())
open_ = [c for c in items if C.is_open(c)]
m = st.columns(5)
m[0].metric("Hồ sơ đang mở", len(open_))
m[1].metric("Chờ lãnh đạo duyệt", sum(C.stage(c)["kind"] == "approve" for c in open_))
m[2].metric("Sắp đến hạn (≤ 1 ngày LV)", sum((C.days_left(c) or 99) <= 1 for c in open_))
m[3].metric("STR / phản hồi đã gửi", sum(bool(c["submitted_ref"]) for c in items))
m[4].metric("Đóng do báo động giả", sum(c["decision"] == "Báo động giả" for c in items))

st.subheader("Bức tranh chung")
common = [
    {"name": "4 nguồn đầu vào", "role": "system", "role_name": "Chi nhánh · Cơ quan NN · Engine · Rà soát",
     "ai": "Chuẩn hóa thành một hồ sơ"},
    {"name": "Tiếp nhận & phân công", "role": "lead", "role_name": C.ROLES["lead"], "ai": "Ưu tiên theo điểm AI, QAPE"},
    {"name": "Điều tra / rà soát", "role": "officer", "role_name": C.ROLES["officer"],
     "ai": "Giao dịch, mạng lưới, SHAP"},
    {"name": "Kết luận", "role": "officer", "role_name": C.ROLES["officer"], "ai": "Dự thảo STR điền sẵn"},
    {"name": "Phê duyệt (4 mắt)", "role": "lead", "role_name": C.ROLES["lead"], "ai": "Tóm tắt rủi ro"},
    {"name": "Gửi NHNN / phản hồi cơ quan", "role": "officer", "role_name": C.ROLES["officer"],
     "ai": "Xuất báo cáo"},
    {"name": "Lưu trữ & học lại", "role": "system", "role_name": C.ROLES["system"],
     "ai": "Kết luận → nhãn cho mô hình"},
]
st.markdown(ui.flow_html(common), unsafe_allow_html=True)
st.caption("Vai trò: "
           + " ".join(f'<span class="fg-lane {k}">{v}</span>' for k, v in C.ROLES.items())
           + " · số trên góc mỗi bước = số hồ sơ đang nằm ở bước đó.", unsafe_allow_html=True)

for code, flow in C.FLOWS.items():
    with st.container(border=True):
        h1, h2 = st.columns([4, 1])
        sla = (f"Hạn xử lý mặc định: {flow['sla_days']} ngày làm việc" if flow["sla_days"]
               else "Hạn xử lý: theo hạn ghi trong văn bản yêu cầu")
        h1.markdown(f"#### {flow['icon']} Luồng {code[1]} · {flow['name']}")
        h1.caption(f"Khởi phát: {flow['trigger']} · {sla}")
        mine = [c for c in open_ if c["flow"] == code]
        counts = [sum(c["stage"] == i for c in mine) for i in range(len(flow["stages"]))]
        if h2.button(f"Mở {len(mine)} hồ sơ", key=f"go_{code}", use_container_width=True):
            st.session_state["case_filter_flow"] = [code]
            st.switch_page("views/case_workspace.py")
        st.markdown(ui.flow_html(C.ui_steps(code), counts=counts), unsafe_allow_html=True)
        st.caption("Kết luận có thể chọn: " + " · ".join(flow["decisions"]))

st.subheader("Phân quyền theo vai trò")
st.dataframe(pd.DataFrame([
    {"Vai trò": C.ROLES["branch"], "Được làm": "Lập báo cáo nội bộ về giao dịch đáng ngờ (Luồng 1)",
     "Không được làm": "Xem kết quả điều tra, kết luận STR"},
    {"Vai trò": C.ROLES["officer"], "Được làm": "Tiếp nhận văn bản, đánh giá cảnh báo, điều tra, kết luận, gửi báo cáo "
     "sau khi được duyệt", "Không được làm": "Tự phê duyệt kết luận của mình; xử lý hồ sơ giao cho người khác"},
    {"Vai trò": C.ROLES["lead"], "Được làm": "Phân công, phê duyệt hoặc trả lại kết luận",
     "Không được làm": "Phê duyệt hồ sơ do chính mình kết luận"},
    {"Vai trò": C.ROLES["system"], "Được làm": "Chấm điểm 100% giao dịch, sinh cảnh báo, lập danh sách rà soát, "
     "tổng hợp bằng chứng, ghi nhật ký", "Không được làm": "Tự kết luận hay tự gửi báo cáo thay con người"},
]), hide_index=True, use_container_width=True)

st.info("Thời hạn ở trên là **tham số cấu hình nội bộ** của bản demo. Khi triển khai, ngân hàng đối chiếu với Luật "
        "Phòng, chống rửa tiền số 14/2022/QH15 (văn bản hợp nhất mới nhất) và các văn bản hướng dẫn hiện hành. Việc "
        "\"gửi NHNN\" và \"phản hồi cơ quan\" trong bản demo là **mô phỏng**, chưa kết nối hệ thống thật.")
ui.source_note("Hồ sơ lưu trong phiên làm việc hiện tại. Các hồ sơ gắn nhãn MINH HỌA được tạo sẵn để trình diễn; "
               "tài khoản, giao dịch và điểm rủi ro trong đó là dữ liệu và điểm thật của AMLWorld HI-Medium (val).")
