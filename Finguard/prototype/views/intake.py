from datetime import date

import pandas as pd
import streamlit as st

import cases as C
import core
import inference as inf
import ui

ui.header("Tiếp nhận hồ sơ",
          "Mỗi luồng có biểu mẫu tiếp nhận riêng. Ngay khi gửi, FinGuard tra cứu các tài khoản trong dữ liệu đã chấm "
          "điểm và gợi ý mức ưu tiên — hồ sơ được chuyển sang Bộ phận PCRT để phân công.",
          kicker="Anti-Money Laundering Operations")

store = C.get_store()
user = st.session_state.get("user", "Cán bộ PCRT 01")
known = C.known_accounts()
acc_risk = inf.account_risk()
clusters = inf.alert_clusters()


def precheck(accounts: list[str]) -> None:
    """Kiểm tra nhanh bằng dữ liệu thật trước khi tạo hồ sơ."""
    if not accounts:
        return
    rows = acc_risk.reindex(accounts)
    st.dataframe(pd.DataFrame({
        "Tài khoản": accounts,
        "Có trong dữ liệu": ["✓" if a in known else "✗ không thấy" for a in accounts],
        "GD gửi đi bị cảnh báo": rows["alerts"].fillna(0).astype(int).to_numpy(),
        "Điểm cao nhất": rows["max_score"].round(3).to_numpy(),
    }), hide_index=True, use_container_width=True)


def created(case: dict) -> None:
    ev = C.evidence(case)
    st.success(f"Đã tạo hồ sơ **{case['id']}** · bước hiện tại: {C.stage(case)['name']}. FinGuard tìm thấy "
               f"{ev['alerts']} giao dịch bị cảnh báo ({ev['critical']} 🔴) quanh các tài khoản; gợi ý ưu tiên: "
               f"**{C.suggested_priority(ev)}**.")
    C.focus(case["id"])


def fill(prefix: str, accounts: str, **extra) -> None:
    st.session_state[f"{prefix}_acc"] = accounts
    for k, v in extra.items():
        st.session_state[f"{prefix}_{k}"] = v


def example_account(rank: int) -> str:
    """Một tài khoản thật có nhiều cảnh báo (để điền ví dụ)."""
    sus = acc_risk[acc_risk["alerts"] > 0].index
    return sus[min(rank, len(sus) - 1)]


t1, t2, t3, t4 = st.tabs([f"{C.FLOWS[k]['icon']} Luồng {k[1]} · {C.FLOWS[k]['name']}" for k in C.FLOWS])

# ---------------------------------------------------------------- Luồng 1
with t1:
    st.caption("Do giao dịch viên / kiểm soát viên tại Chi nhánh, Phòng giao dịch lập khi phát hiện dấu hiệu tại quầy.")
    if C.USERS.get(user) != "branch":
        st.info("Bạn đang đăng nhập với vai trò khác Chi nhánh / PGD. Bản demo vẫn cho phép lập để thử; nhật ký sẽ ghi "
                "đúng người lập.")
    st.button("Điền ví dụ từ dữ liệu", key="ex1", on_click=fill,
              args=("l1", example_account(5)), kwargs={"desc": "Khách hàng thực hiện nhiều lệnh chuyển trong thời gian "
                                                       "ngắn cho các người nhận mới, không giải thích được mục đích."})
    with st.form("f1"):
        a, b = st.columns(2)
        unit = a.selectbox("Đơn vị báo cáo", ["Chi nhánh Hà Nội", "Chi nhánh TP. Hồ Chí Minh", "Chi nhánh Đà Nẵng",
                                              "PGD Cầu Giấy", "PGD Quận 1"])
        reporter = b.text_input("Người lập", value=user)
        acc = st.text_area("Tài khoản nghi vấn (mỗi dòng một tài khoản)", key="l1_acc", height=80,
                           placeholder="vd. B0129_8008D3A70")
        tx = st.text_input("Mã giao dịch liên quan (nếu có)", placeholder="vd. TX-133397, TX-055651")
        flags = st.multiselect("Dấu hiệu nhận biết tại quầy", [
            "Chuyển tiền nhanh qua nhiều tài khoản", "Giao dịch không phù hợp nghề nghiệp / thu nhập",
            "Khách hàng từ chối hoặc né tránh cung cấp thông tin", "Tài khoản mới mở giao dịch giá trị lớn",
            "Nghi vấn tài khoản thuê, mượn, mua bán", "Nhiều người lạ cùng chuyển tiền vào một tài khoản",
            "Chuyển tiền ra nước ngoài không rõ mục đích", "Khác"])
        desc = st.text_area("Mô tả sự việc", key="l1_desc", height=90)
        pri = st.select_slider("Mức độ khẩn (theo đánh giá tại quầy)", C.PRIORITIES[::-1], value="Trung bình")
        ok = st.form_submit_button("Gửi lên Bộ phận PCRT", type="primary")
    if ok:
        accounts = C.parse_accounts(acc)
        if not accounts and not C.parse_tx(tx):
            st.error("Cần ít nhất một tài khoản hoặc mã giao dịch.")
        else:
            precheck(accounts)
            case = C.new_case(store, "L1", title=(desc[:70] + "…") if len(desc) > 70 else (desc or "Báo cáo nội bộ"),
                              accounts=accounts, tx_ids=C.parse_tx(tx), priority=pri, actor=reporter or user,
                              source={"Đơn vị báo cáo": unit, "Người lập": reporter,
                                      "Dấu hiệu tại quầy": "; ".join(flags), "Mô tả": desc})
            created(case)

# ---------------------------------------------------------------- Luồng 2
with t2:
    st.caption("Văn bản yêu cầu của cơ quan nhà nước có thẩm quyền. Hạn xử lý lấy theo hạn ghi trong văn bản.")
    st.button("Điền ví dụ từ dữ liệu", key="ex2", on_click=fill,
              args=("l2", "\n".join(clusters.iloc[min(4, len(clusters) - 1)]["members"][:2]) if not clusters.empty
                    else example_account(0)))
    with st.form("f2"):
        a, b, c = st.columns(3)
        agency = a.selectbox("Cơ quan yêu cầu", ["NHNN — Cục Phòng, chống rửa tiền", "Bộ Công an / Cơ quan điều tra",
                                                 "Viện kiểm sát", "Tòa án", "Cơ quan thuế", "Khác"])
        no = b.text_input("Số / ký hiệu văn bản")
        doc_date = c.date_input("Ngày văn bản", value=date.today(), format="DD/MM/YYYY")
        a, b = st.columns(2)
        kind = a.selectbox("Loại yêu cầu", ["Cung cấp thông tin tài khoản & giao dịch", "Rà soát giao dịch đáng ngờ",
                                            "Phong tỏa / tạm dừng giao dịch theo yêu cầu", "Khác"])
        due = b.date_input("Hạn phản hồi", value=C.business_due(date.today(), 5), format="DD/MM/YYYY")
        acc = st.text_area("Tài khoản / đối tượng cần rà soát (mỗi dòng một tài khoản)", key="l2_acc", height=80)
        content = st.text_area("Nội dung yêu cầu", height=80)
        secret = st.checkbox("Văn bản mật — hạn chế người xem")
        ok = st.form_submit_button("Tiếp nhận văn bản", type="primary")
    if ok:
        accounts = C.parse_accounts(acc)
        if not accounts:
            st.error("Cần ít nhất một tài khoản cần rà soát.")
        else:
            precheck(accounts)
            missing = [x for x in accounts if x not in known]
            if missing:
                st.warning(f"{len(missing)} tài khoản không có trong dữ liệu — vẫn tạo hồ sơ để phản hồi "
                           "\"không phát sinh giao dịch\".")
            left = int(pd.Timestamp(due).to_period("D").ordinal - pd.Timestamp(date.today()).to_period("D").ordinal)
            case = C.new_case(store, "L2", title=f"{kind} — {len(accounts)} tài khoản",
                              accounts=accounts, priority="Khẩn" if left <= 3 else "Cao", actor=user, due=due,
                              source={"Cơ quan yêu cầu": agency, "Số văn bản": no,
                                      "Ngày văn bản": f"{doc_date:%d/%m/%Y}", "Loại yêu cầu": kind,
                                      "Nội dung": content, "Độ mật": "Mật" if secret else "Thường"})
            created(case)

# ---------------------------------------------------------------- Luồng 3
with t3:
    st.caption("Cảnh báo do engine FinGuard sinh ra (🔴 Chặn ngay / 🟡 Cần xác minh). Có thể mở hồ sơ theo từng "
               "cảnh báo hoặc theo cả một cụm mạng lưới.")
    df = core.sample()
    al = df[df["level"] != "low"].sort_values("score_he_thong", ascending=False)
    al = al[~al["tx_id"].isin({t for c in store["items"].values() for t in c["tx_ids"]})]
    by = st.radio("Mở hồ sơ theo", ["Cảnh báo đơn lẻ", "Cụm mạng lưới"], horizontal=True)
    if by == "Cảnh báo đơn lẻ":
        top = al.head(200)
        show = pd.DataFrame({
            "Chọn": False, "Transaction ID": top["tx_id"].map(lambda v: f"TX-{int(v):06d}"),
            "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in top["level"]],
            "Điểm": (100 * top["score_he_thong"]).round(3), "Từ": top["account_id"].astype(str),
            "Đến": top["counterparty_id"].astype(str), "Số tiền": top["amount"].round(2),
            "Tiền tệ": top["currency"].astype(str)})
        st.caption(f"{core.fmt_num(len(al))} cảnh báo chưa có hồ sơ · hiển thị 200 cảnh báo điểm cao nhất.")
        ed = st.data_editor(show, hide_index=True, use_container_width=True, height=300, key="l3_pick",
                            disabled=[c for c in show.columns if c != "Chọn"])
        pick = top[ed["Chọn"].to_numpy()]
        if st.button(f"Tạo {len(pick)} hồ sơ", type="primary", disabled=pick.empty):
            for r in pick.itertuples():
                case = C.new_case(store, "L3", title=f"Cảnh báo {core.LEVELS[r.level][0]} TX-{int(r.tx_id):06d}",
                                  accounts=[str(r.account_id), str(r.counterparty_id)], tx_ids=[int(r.tx_id)],
                                  priority="Khẩn" if r.level == "critical" else "Trung bình",
                                  source={"Nguồn": "Engine FinGuard (GBDT 28 + DRRE R7)",
                                          "Mã giao dịch": f"TX-{int(r.tx_id):06d}"})
            created(case)
    elif not clusters.empty:
        cid = st.selectbox("Cụm", clusters["cluster"], format_func=lambda c: (
            f"{c} · {int(clusters.set_index('cluster').loc[c, 'accounts'])} tài khoản · "
            f"{int(clusters.set_index('cluster').loc[c, 'critical'])} GD 🔴"))
        cl = clusters.set_index("cluster").loc[cid]
        st.caption(f"{cl['accounts']} tài khoản, {cl['transactions']} giao dịch bị cảnh báo, tổng "
                   f"{core.fmt_num(cl['total_amount'])}.")
        if st.button("Tạo hồ sơ cho cả cụm", type="primary"):
            txs = df[(df["level"] != "low") & df["account_id"].astype(str).isin(cl["members"])]["tx_id"]
            case = C.new_case(store, "L3", title=f"Mạng lưới đáng ngờ {cid} ({cl['accounts']} tài khoản)",
                              accounts=list(cl["members"]), tx_ids=list(txs), priority="Khẩn",
                              source={"Nguồn": "Phân tích mạng lưới FinGuard", "Cụm": cid})
            created(case)

# ---------------------------------------------------------------- Luồng 4
with t4:
    st.caption("Hệ thống lập danh sách khách hàng cần rà soát tăng cường theo tiêu chí; lãnh đạo chốt danh sách và "
               "phân công.")
    a, b = st.columns(2)
    min_alerts = a.slider("Số giao dịch bị cảnh báo tối thiểu", 1, 10, 3)
    min_score = b.slider("Điểm cao nhất tối thiểu", 99.0, 100.0, 99.9, step=0.01)
    used = {x for c in store["items"].values() if c["flow"] == "L4" for x in c["accounts"]}
    cand = acc_risk[(acc_risk["alerts"] >= min_alerts) & (acc_risk["max_score"] >= min_score)
                    & ~acc_risk.index.isin(list(used))]
    show = pd.DataFrame({"Chọn": False, "Tài khoản": cand.index, "GD bị cảnh báo": cand["alerts"].astype(int),
                         "Điểm cao nhất": cand["max_score"].round(3), "Số GD gửi": cand["sent"].astype(int),
                         "Số GD nhận": cand["received"].astype(int)})
    st.caption(f"{len(cand)} tài khoản đạt tiêu chí và chưa có hồ sơ rà soát.")
    ed = st.data_editor(show.head(300), hide_index=True, use_container_width=True, height=300, key="l4_pick",
                        disabled=[c for c in show.columns if c != "Chọn"])
    chosen = ed.loc[ed["Chọn"], "Tài khoản"].tolist()
    if st.button(f"Lập {len(chosen)} hồ sơ rà soát", type="primary", disabled=not chosen):
        for x in chosen:
            case = C.new_case(store, "L4", title=f"Rà soát định kỳ tài khoản {x}", accounts=[x], priority="Cao",
                              source={"Tiêu chí": f"≥ {min_alerts} GD bị cảnh báo, điểm ≥ {min_score}",
                                      "Số cảnh báo": int(cand.loc[x, "alerts"])})
        created(case)

if st.session_state.get("open_case"):
    st.page_link("views/case_workspace.py", label=f"Mở hồ sơ {st.session_state['open_case']} →", icon="📁")
