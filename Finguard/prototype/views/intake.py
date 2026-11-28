from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

import cases as C
import core
import inference as inf
import ui

svc, user = C.service(), C.current_user()
cfg = svc.cfg
role = svc.role(user)
ui.header("Tiếp nhận hồ sơ",
          "Bốn nguồn tiếp nhận theo đặc tả — không phải mọi hồ sơ đều xuất phát từ AI. Hồ sơ mới ở trạng thái «Mới», "
          "chờ đánh giá ban đầu. Quyền tạo hồ sơ kiểm ở tầng xử lý.", kicker="AML Case Management")
st.caption(f"Đang đăng nhập: **{C.user_label(svc, user)}** · {cfg['roles'][role]}")

known = C.known_accounts()
acc_risk = inf.account_risk()


def precheck(accounts: list[str]) -> None:
    if accounts:
        rows = acc_risk.reindex(accounts)
        st.dataframe(pd.DataFrame({
            "Tài khoản": accounts, "Có trong dữ liệu": ["✓" if a in known else "✗ không thấy" for a in accounts],
            "GD gửi đi bị cảnh báo": rows["alerts"].fillna(0).astype(int).to_numpy(),
            "Điểm cao nhất": rows["max_score"].round(3).to_numpy()}), hide_index=True, use_container_width=True)


def create(**kw) -> None:
    try:
        cid = svc.create_case(user, **kw)
    except (C.PermissionDenied, C.WorkflowError) as exc:
        st.error(str(exc))
        return
    case = svc.get_case(cid)
    ev = C.evidence(case)
    st.success(f"Đã tạo hồ sơ **{cid}** · trạng thái «{case['status_label']}» · hạn {case['due_date'] or '—'}. FinGuard tìm "
               f"thấy {ev['alerts']} giao dịch bị cảnh báo ({ev['critical']} 🔴) quanh các tài khoản; gợi ý ưu tiên "
               f"**{C.suggested_priority(ev)}**.")
    C.focus(cid)


def fill(prefix: str, accounts: str) -> None:
    st.session_state[f"{prefix}_acc"] = accounts


tabs = st.tabs([f"{C.SOURCE_ICON[k]} {v['label']}" for k, v in cfg["sources"].items()])

with tabs[0]:  # BRANCH_REFERRAL
    st.caption("Giao dịch viên / kiểm soát viên tại Chi nhánh, PGD chuyển thông tin giao dịch đáng ngờ.")
    st.button("Điền ví dụ từ dữ liệu", key="ex1", on_click=fill,
              args=("b", acc_risk[acc_risk["alerts"] > 0].index[5]))
    with st.form("f_branch"):
        a, b = st.columns(2)
        unit = a.selectbox("Đơn vị chuyển", ["Chi nhánh Hà Nội", "Chi nhánh TP. Hồ Chí Minh", "Chi nhánh Đà Nẵng",
                                             "PGD Cầu Giấy", "PGD Quận 1"])
        pri = b.selectbox("Mức ưu tiên đề xuất", cfg["priorities"], index=2)
        acc = st.text_area("Tài khoản nghi vấn (mỗi dòng một)", key="b_acc", height=70)
        tx = st.text_input("Mã giao dịch trên web (nếu có)", placeholder="vd. TX-133397")
        flags = st.multiselect("Dấu hiệu tại quầy", [
            "Chuyển tiền nhanh qua nhiều tài khoản", "Không phù hợp nghề nghiệp / thu nhập", "Né tránh cung cấp thông tin",
            "Tài khoản mới mở giao dịch lớn", "Nghi vấn tài khoản thuê / mượn", "Nhiều người lạ cùng chuyển vào", "Khác"])
        desc = st.text_area("Mô tả sự việc", height=80)
        ok = st.form_submit_button("Chuyển lên Bộ phận PCRT", type="primary")
    if ok:
        accounts = C.parse_accounts(acc)
        precheck(accounts)
        create(source_type="BRANCH_REFERRAL", title=(desc[:70] or "Chi nhánh chuyển thông tin giao dịch đáng ngờ"),
               description=desc, priority=pri, accounts=accounts, tx_keys=[C.key_of(t) for t in C.parse_tx(tx)],
               source_ref=unit, source_detail={"Đơn vị": unit, "Dấu hiệu tại quầy": "; ".join(flags)})

with tabs[1]:  # EXTERNAL_REQUEST
    st.caption("Văn bản yêu cầu của NHNN, Bộ Công an, Viện kiểm sát, Tòa án… Hạn xử lý lấy theo văn bản.")
    with st.form("f_ext"):
        a, b, c = st.columns(3)
        agency = a.selectbox("Cơ quan yêu cầu", ["NHNN — Cục Phòng, chống rửa tiền", "Bộ Công an / Cơ quan điều tra",
                                                 "Viện kiểm sát", "Tòa án", "Cơ quan thuế", "Khác"])
        no = b.text_input("Số / ký hiệu văn bản")
        doc_date = c.date_input("Ngày văn bản", value=date.today(), format="DD/MM/YYYY")
        a, b = st.columns(2)
        kind = a.selectbox("Loại yêu cầu", ["Cung cấp thông tin tài khoản & giao dịch", "Rà soát giao dịch đáng ngờ",
                                            "Phong tỏa / tạm dừng giao dịch theo yêu cầu", "Khác"])
        due = b.date_input("Hạn phản hồi", value=pd.Timestamp(np.busday_offset(np.datetime64(date.today(), "D"), 5,
                                                                                roll="forward")).date(), format="DD/MM/YYYY")
        acc = st.text_area("Tài khoản / đối tượng cần rà soát", height=70)
        content = st.text_area("Nội dung yêu cầu", height=70)
        ok = st.form_submit_button("Tiếp nhận văn bản", type="primary")
    if ok:
        accounts = C.parse_accounts(acc)
        precheck(accounts)
        create(source_type="EXTERNAL_REQUEST", title=f"{kind} — {len(accounts)} tài khoản", description=content,
               priority="Khẩn" if (due - date.today()).days <= 3 else "Cao", accounts=accounts, source_ref=no or None,
               due_date=str(due), source_detail={"Cơ quan": agency, "Ngày văn bản": f"{doc_date:%d/%m/%Y}",
                                                 "Loại yêu cầu": kind})

with tabs[2]:  # INTERNAL_DETECTION
    st.caption("Cảnh báo của mô hình / quy tắc / FA Detection Engine. Cảnh báo được lưu vào bảng alerts; một cảnh báo chỉ "
               "thuộc một hồ sơ đang mở.")
    df = core.sample()
    al = df[df["level"] != "low"].sort_values("score_he_thong", ascending=False).head(200)
    keys = [C.key_of(int(t)) for t in al["tx_id"]]
    taken = {k: svc.open_case_of_alert(a["alert_id"]) for k in keys if (a := svc.alert_by_key(k))}
    show = pd.DataFrame({"Chọn": False, "Transaction ID": al["tx_id"].map(lambda v: f"TX-{int(v):06d}"),
                         "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in al["level"]],
                         "Điểm": (100 * al["score_he_thong"]).round(3), "Từ": al["account_id"].astype(str),
                         "Đến": al["counterparty_id"].astype(str), "Hồ sơ đang mở": [taken.get(k) or "" for k in keys]})
    ed = st.data_editor(show, hide_index=True, use_container_width=True, height=300, key="int_pick",
                        disabled=[c for c in show.columns if c != "Chọn"])
    pick = al[ed["Chọn"].to_numpy()]
    one = st.toggle("Gộp các cảnh báo đã chọn vào MỘT hồ sơ", value=True)
    if st.button(f"Tạo hồ sơ từ {len(pick)} cảnh báo", type="primary", disabled=pick.empty):
        try:
            groups = [pick] if one else [pick.iloc[[i]] for i in range(len(pick))]
            for g in groups:
                ids = [C.register_window_alert(svc, user, int(t)) for t in g["tx_id"]]
                top = g.iloc[0]
                create(source_type="INTERNAL_DETECTION",
                       title=f"Cảnh báo {core.LEVELS[top['level']][0]} TX-{int(top['tx_id']):06d}"
                             + (f" và {len(g) - 1} cảnh báo khác" if len(g) > 1 else ""),
                       priority="Khẩn" if (g["level"] == "critical").any() else "Trung bình",
                       accounts=sorted(set(g["account_id"].astype(str)) | set(g["counterparty_id"].astype(str))),
                       tx_keys=[C.key_of(int(t)) for t in g["tx_id"]], alert_ids=ids, source_ref=ids[0],
                       source_detail={"Nguồn": "Engine FinGuard (GBDT 28 + DRRE R7)", "Số cảnh báo": len(ids)})
        except (C.PermissionDenied, C.WorkflowError) as exc:
            st.error(str(exc))

with tabs[3]:  # MANUAL_REFERRAL
    st.caption("Đơn vị nội bộ hoặc cán bộ PCRT tự khởi tạo — gồm rà soát định kỳ khách hàng rủi ro cao.")
    mode = st.radio("Hình thức", ["Rà soát định kỳ theo tiêu chí", "Khởi tạo thủ công"], horizontal=True)
    if mode == "Khởi tạo thủ công":
        with st.form("f_manual"):
            a, b = st.columns(2)
            unit = a.selectbox("Đơn vị / người đề nghị", ["Bộ phận PCRT", "Khối Quản trị rủi ro", "Kiểm toán nội bộ",
                                                          "Khối Khách hàng doanh nghiệp", "Khác"])
            pri = b.selectbox("Mức ưu tiên", cfg["priorities"], index=2)
            title = st.text_input("Tiêu đề")
            acc = st.text_area("Tài khoản liên quan", height=70)
            desc = st.text_area("Nội dung đề nghị rà soát", height=80)
            ok = st.form_submit_button("Khởi tạo hồ sơ", type="primary")
        if ok:
            accounts = C.parse_accounts(acc)
            precheck(accounts)
            create(source_type="MANUAL_REFERRAL", title=title, description=desc, priority=pri, accounts=accounts,
                   source_ref=unit, source_detail={"Đơn vị đề nghị": unit})
    else:
        a, b = st.columns(2)
        min_alerts = a.slider("Số giao dịch bị cảnh báo tối thiểu", 1, 10, 3)
        min_score = b.slider("Điểm cao nhất tối thiểu", 99.0, 100.0, 99.9, step=0.01)
        cand = acc_risk[(acc_risk["alerts"] >= min_alerts) & (acc_risk["max_score"] >= min_score)]
        show = pd.DataFrame({"Chọn": False, "Tài khoản": cand.index, "GD bị cảnh báo": cand["alerts"].astype(int),
                             "Điểm cao nhất": cand["max_score"].round(3)})
        st.caption(f"{len(cand)} tài khoản đạt tiêu chí.")
        ed = st.data_editor(show.head(300), hide_index=True, use_container_width=True, height=280, key="man_pick",
                            disabled=[c for c in show.columns if c != "Chọn"])
        chosen = ed.loc[ed["Chọn"], "Tài khoản"].tolist()
        if st.button(f"Lập {len(chosen)} hồ sơ rà soát định kỳ", type="primary", disabled=not chosen):
            for x in chosen:
                create(source_type="MANUAL_REFERRAL", title=f"Rà soát định kỳ tài khoản {x}", priority="Cao", accounts=[x],
                       source_ref="Rà soát định kỳ", source_detail={"Tiêu chí": f"≥ {min_alerts} GD bị cảnh báo, điểm ≥ "
                                                                                 f"{min_score}",
                                                                     "Số cảnh báo": int(cand.loc[x, "alerts"])})

if st.session_state.get("open_case"):
    st.page_link("views/case_workspace.py", label=f"Mở hồ sơ {st.session_state['open_case']} →", icon="📁")
