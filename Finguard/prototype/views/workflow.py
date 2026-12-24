import pandas as pd
import streamlit as st

import cases as C
import ui

svc = C.service()
cfg = svc.cfg
ui.header("Quy trình nghiệp vụ PCRT",
          "Bốn nguồn tiếp nhận cùng đi vào MỘT vòng đời hồ sơ: đánh giá ban đầu → phân công → điều tra → kết luận → rà "
          "soát → phê duyệt → quyết định báo cáo. Quy trình đọc từ config/fa2_case_workflow.yaml; quyền kiểm ở tầng xử "
          "lý (CaseService), không chỉ ẩn nút.", kicker="AML Case Management")

counts = svc.counts_by_status()
open_n = sum(v for k, v in counts.items() if k not in svc.terminal)
m = st.columns(5)
m[0].metric("Hồ sơ đang mở", open_n)
m[1].metric("Chờ rà soát", counts.get("PENDING_REVIEW", 0))
m[2].metric("Chờ phê duyệt", counts.get("PENDING_APPROVAL", 0))
m[3].metric("Bị trả lại", counts.get("RETURNED", 0))
m[4].metric("Đã báo cáo (mô phỏng)", counts.get("REPORTED", 0))

st.subheader("Vòng đời hồ sơ")
role_of = {"NEW": "system", "INITIAL_ASSESSMENT": "lead", "ASSIGNED": "lead", "UNDER_INVESTIGATION": "officer",
           "INVESTIGATION_COMPLETED": "officer", "PENDING_REVIEW": "branch", "PENDING_APPROVAL": "lead",
           "APPROVED": "lead", "STR_DRAFTING": "officer", "REPORTED": "lead", "CLOSED": "system"}
who = {"NEW": "Tiếp nhận (4 nguồn)", "INITIAL_ASSESSMENT": "Rà soát / Lãnh đạo", "ASSIGNED": "Lãnh đạo PCRT",
       "UNDER_INVESTIGATION": "Cán bộ điều tra", "INVESTIGATION_COMPLETED": "Cán bộ điều tra", "PENDING_REVIEW": "Cán bộ rà soát",
       "PENDING_APPROVAL": "Lãnh đạo PCRT", "APPROVED": "Lãnh đạo PCRT", "STR_DRAFTING": "Cán bộ điều tra",
       "REPORTED": "Lãnh đạo PCRT", "CLOSED": "Lưu trữ"}
steps = [{"name": cfg["statuses"][s][0], "role": role_of[s], "role_name": who[s],
          "ai": f"{counts.get(s, 0)} hồ sơ"} for s in C.LIFECYCLE]
st.markdown(ui.flow_html(steps, counts=[counts.get(s, 0) for s in C.LIFECYCLE]), unsafe_allow_html=True)
st.caption(f"Nhánh rẽ: **{cfg['statuses']['PENDING_INFO'][0]}** ({counts.get('PENDING_INFO', 0)}) ↔ Đang điều tra · "
           f"**{cfg['statuses']['RETURNED'][0]}** ({counts.get('RETURNED', 0)}) → tiếp tục điều tra · đóng sớm ở đánh giá "
           "ban đầu · gộp hồ sơ trùng · tách hồ sơ · chuyển cán bộ.")

st.subheader("Bốn nguồn tiếp nhận")
cases_all = svc.list_cases("u_admin", include_closed=True)
by_src = pd.Series([c["source_type"] for c in cases_all]).value_counts()
cols = st.columns(4)
for col, (code, s) in zip(cols, cfg["sources"].items()):
    with col:
        ui.card(f"{C.SOURCE_ICON[code]} {s['label']}",
                f"{int(by_src.get(code, 0))} hồ sơ · hạn xử lý: "
                + (f"{s['sla_days']} ngày làm việc" if s["sla_days"] else "theo văn bản yêu cầu")
                + (" · có thể do hệ thống tạo" if code == "INTERNAL_DETECTION" else " · do con người tạo"))

st.subheader("Quy tắc chuyển trạng thái")
st.dataframe(pd.DataFrame([{
    "Hành động": cfg["labels"][t["action"]], "Từ": ", ".join(cfg["statuses"][f][0] for f in t["from"]),
    "Sang": cfg["statuses"][t["to"]][0], "Vai trò": ", ".join(cfg["roles"][r].split(" — ")[0] for r in t["roles"]),
    "Bắt buộc": ", ".join({"reason": "lý do", "assignee": "người được giao", "conclusion": "kết luận",
                           "findings": "kết quả điều tra"}[x] for x in t.get("requires", [])) or "—",
    "Chỉ người được giao": "✓" if t.get("assignee_only") else "",
    "Cấm AI": "✓" if t.get("human_only") else ""} for t in cfg["transitions"]]),
    hide_index=True, use_container_width=True, height=420,
    column_config={"Hành động": st.column_config.TextColumn(width=235), "Từ": st.column_config.TextColumn(width=165),
                   "Sang": st.column_config.TextColumn(width=165), "Vai trò": st.column_config.TextColumn(width=335),
                   "Bắt buộc": st.column_config.TextColumn(width=175), "Chỉ người được giao": st.column_config.TextColumn(width=135),
                   "Cấm AI": st.column_config.TextColumn(width=70)})

st.subheader("Ma trận phân quyền")
roles = [r for r in cfg["roles"] if r != "system"] + ["system"]
rows = []
for t in cfg["transitions"]:
    rows.append({"Quyền": cfg["labels"][t["action"]], **{cfg["roles"][r].split(" — ")[0]: "✓" if r in t["roles"] else ""
                                                        for r in roles}})
for perm, allowed in cfg["permissions"].items():
    rows.append({"Quyền": perm, **{cfg["roles"][r].split(" — ")[0]: "✓" if r in allowed else "" for r in roles}})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=420)
st.info("Quy tắc cứng trong mã (không cấu hình được): Hệ thống AI không thực hiện bất kỳ bước nào có con người quyết định "
        "(không tự kết luận, không tự phê duyệt) · Người kết luận ≠ người rà soát ≠ người phê duyệt trên cùng hồ sơ · Một "
        "cảnh báo chỉ thuộc một hồ sơ đang mở · Nhật ký kiểm toán, lịch sử trạng thái và bản ghi phê duyệt chỉ được ghi thêm.")
ui.source_note("Hồ sơ lưu trong SQLite (prototype/data/cases.sqlite) dùng chung cho mọi người xem bản demo. Hồ sơ đánh dấu "
               "MINH HỌA dùng tài khoản & giao dịch thật của AMLWorld; tên cơ quan, số văn bản là giả định. Gửi STR là mô phỏng.")
