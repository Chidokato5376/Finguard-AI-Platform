import pandas as pd
import streamlit as st

import cases as C
import ui

svc, user = C.service(), C.current_user()
cfg = svc.cfg
role = svc.role(user)
ui.header("Quản trị & nhật ký kiểm toán",
          "Người dùng và vai trò, nhật ký kiểm toán toàn hệ thống, cấu hình quy trình. Quản trị viên quản lý tài khoản và "
          "cấu hình nhưng KHÔNG xử lý hay phê duyệt hồ sơ (tách bạch nhiệm vụ).", kicker="System Administration")
st.caption(f"Đăng nhập: **{C.user_label(svc, user)}** · {cfg['roles'][role]}")

tabs = st.tabs(["Người dùng & vai trò", "Nhật ký kiểm toán", "Cấu hình quy trình", "Cơ sở dữ liệu"])

with tabs[0]:
    users = pd.DataFrame(svc.users())
    users["Vai trò"] = users["role"].map(cfg["roles"])
    st.dataframe(users.rename(columns={"user_id": "Mã", "name": "Tên", "active": "Hoạt động"})[["Mã", "Tên", "Vai trò", "Hoạt động"]],
                 hide_index=True, use_container_width=True)
    if not svc.can(user, "manage_users"):
        st.info("Chỉ Quản trị hệ thống được thêm người dùng hay đổi vai trò (kiểm ở tầng xử lý).")
    else:
        a, b = st.columns(2)
        with a, st.form("add_user", clear_on_submit=True):
            st.markdown("**Thêm người dùng**")
            uid = st.text_input("Mã (vd. u_inv3)")
            name = st.text_input("Tên hiển thị")
            r = st.selectbox("Vai trò", [x for x in cfg["roles"] if x != "system"], format_func=cfg["roles"].get)
            if st.form_submit_button("Thêm"):
                try:
                    svc.add_user(user, uid.strip(), name.strip() or uid.strip(), r)
                    st.rerun()
                except (C.PermissionDenied, C.WorkflowError, Exception) as exc:  # noqa: BLE001 — trùng mã, …
                    st.error(str(exc))
        with b, st.form("edit_user"):
            st.markdown("**Đổi vai trò / khóa tài khoản**")
            target = st.selectbox("Người dùng", [u for u in users["user_id"] if u not in ("system", user)],
                                  format_func=lambda u: C.user_label(svc, u))
            r = st.selectbox("Vai trò mới", [x for x in cfg["roles"] if x != "system"], format_func=cfg["roles"].get)
            active = st.toggle("Đang hoạt động", value=True)
            if st.form_submit_button("Lưu"):
                try:
                    svc.set_user(user, target, role=r, active=active)
                    st.rerun()
                except (C.PermissionDenied, C.WorkflowError) as exc:
                    st.error(str(exc))
        st.caption("Mọi thay đổi người dùng ghi vào nhật ký kiểm toán; quản trị viên không tự đổi vai trò của chính mình.")

with tabs[1]:
    if not svc.can(user, "view_audit"):
        st.info("Vai trò hiện tại không được xem nhật ký toàn hệ thống (chỉ xem nhật ký của hồ sơ mình được xem).")
    else:
        rows = pd.DataFrame(svc.audit(user, limit=2000))
        if rows.empty:
            st.caption("Chưa có bản ghi.")
        else:
            c1, c2, c3 = st.columns(3)
            who = c1.multiselect("Người thực hiện", sorted(rows["user_id"].unique()), format_func=lambda u: C.user_label(svc, u))
            act = c2.multiselect("Hành động", sorted(rows["action"].unique()))
            case = c3.text_input("Mã hồ sơ")
            view = rows
            if who:
                view = view[view["user_id"].isin(who)]
            if act:
                view = view[view["action"].isin(act)]
            if case.strip():
                view = view[view["case_id"].fillna("").str.contains(case.strip(), regex=False)]
            st.dataframe(view.rename(columns={"ts": "Lúc", "user_id": "Người", "case_id": "Hồ sơ", "action": "Hành động",
                                              "field": "Trường", "prev_value": "Trước", "new_value": "Sau", "reason": "Lý do"})
                         .drop(columns="audit_id"), hide_index=True, use_container_width=True, height=440)
            st.download_button("Tải nhật ký (.csv)", view.to_csv(index=False).encode("utf-8-sig"), file_name="audit_log.csv")
            st.caption(f"{len(view):,} bản ghi. Bảng audit_log có trigger chặn UPDATE / DELETE — chỉ được ghi thêm.")

with tabs[2]:
    st.markdown("Quy trình đọc từ `config/fa2_case_workflow.yaml` (đổi file → đổi quy trình, không sửa mã).")
    st.dataframe(pd.DataFrame([{"Mã": k, "Nhãn": v[0], "Kết thúc": "✓" if v[1] else ""} for k, v in cfg["statuses"].items()]),
                 hide_index=True, use_container_width=True)
    st.json({"sources": cfg["sources"], "priorities": cfg["priorities"], "conclusions": cfg["conclusions"]}, expanded=False)

with tabs[3]:
    counts = {t: svc._one(f"SELECT COUNT(*) n FROM {t}")["n"] for t in
              ["users", "cases", "alerts", "case_alerts", "case_accounts", "case_transactions", "case_assignments",
               "investigation_notes", "investigation_evidence", "case_decisions", "approval_records",
               "case_status_history", "audit_log"]}
    st.dataframe(pd.DataFrame({"Bảng": list(counts), "Số dòng": list(counts.values())}), hide_index=True,
                 use_container_width=True)
    st.caption(f"Tệp CSDL: `{C.DB_PATH}` (SQLite, WAL). Trên máy chủ demo, mọi người xem dùng chung CSDL này.")
    if svc.can(user, "reset_demo"):
        with st.form("reset"):
            st.warning("Đặt lại sẽ XÓA toàn bộ hồ sơ, nhật ký và dựng lại bộ hồ sơ minh họa ban đầu. Chỉ dùng cho môi trường demo.")
            confirm = st.text_input("Gõ ĐẶT LẠI để xác nhận")
            if st.form_submit_button("Đặt lại dữ liệu minh họa") and confirm.strip() == "ĐẶT LẠI":
                C.reset_demo(user)
                st.success("Đã đặt lại.")
                st.rerun()
