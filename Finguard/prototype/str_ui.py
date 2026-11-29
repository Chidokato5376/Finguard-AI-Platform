"""Giao diện báo cáo STR (Phase 7) — dùng chung cho tab «Báo cáo STR» của hồ sơ và trang «Báo cáo STR».

Chỉ hiển thị & thu nhận thao tác; mọi kiểm tra quyền, trạng thái, phiên bản nằm ở src/reporting/service.py.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import cases as C
from src.cases import PermissionDenied, WorkflowError
from src.reporting import export as X

ORDER = ["DRAFT", "UNDER_REVIEW", "PENDING_APPROVAL", "APPROVED", "READY_FOR_SUBMISSION", "SUBMITTED_SIM", "ARCHIVED"]
SRC = {"model": "Mô hình", "network": "Mạng lưới", "rule": "Quy tắc"}


@st.cache_data(show_spinner=False, max_entries=64)
def _png(edges_json: str, highlight: tuple) -> bytes | None:
    return X.network_png(json.loads(edges_json), highlight)


def net_png(content: dict) -> bytes | None:
    nd = content["sections"]["network_diagram"]
    return _png(json.dumps(nd["edges"], sort_keys=True), tuple(nd["highlight"]))


def progress(status: str, labels: dict) -> None:
    i = ORDER.index(status)
    st.markdown(" → ".join(f"**:blue[{labels[s]}]**" if k == i else (f":green[✓ {labels[s]}]" if k < i else f":gray[{labels[s]}]")
                           for k, s in enumerate(ORDER)))


def _fields_df(fields) -> pd.DataFrame:
    return pd.DataFrame([{"Trường": f["label"] + (" *" if f["required"] else ""),
                          "Giá trị": ("⚠ CHƯA ĐẦY ĐỦ" if f["required"] else "— không có dữ liệu") if f["missing"] else str(f["value"])}
                         for f in fields])


def show_content(content: dict) -> None:
    comp = content["completeness"]
    if comp["missing"]:
        st.warning(f"Độ đầy đủ {comp['filled']}/{comp['required']} trường bắt buộc. Còn thiếu: "
                   + "; ".join(m["label"] for m in comp["missing"]))
    else:
        st.success(f"Đủ {comp['required']}/{comp['required']} trường bắt buộc.")
    st.caption(f"Cơ sở dữ liệu: {content['meta'].get('data_basis') or '—'}")
    for key, s in content["sections"].items():
        with st.expander(s["title"], expanded=key in ("case_information", "suspicious_indicators")):
            st.dataframe(_fields_df(s["fields"]), hide_index=True, use_container_width=True)
            if s.get("note"):
                st.caption(s["note"])
            if key in ("related_transactions", "related_accounts", "fund_flow_analysis") and s.get("rows"):
                d = pd.DataFrame(s["rows"])[s["columns"]].rename(columns=X.COLS)
                st.dataframe(d, hide_index=True, use_container_width=True, height=min(38 + 35 * len(d), 320))
            if key == "transaction_timeline" and s["events"]:
                st.dataframe(pd.DataFrame(s["events"]).rename(columns={"time": "Thời điểm", "text": "Giao dịch"}),
                             hide_index=True, use_container_width=True, height=min(38 + 35 * len(s["events"]), 280))
            if key == "network_diagram":
                png = net_png(content)
                st.image(png, use_container_width=True) if png else st.caption("Không có giao dịch để vẽ sơ đồ.")
            if key in ("suspicious_indicators",) and s["items"]:
                for it in s["items"]:
                    st.markdown(f"- **{SRC.get(it['source'], it['source'])}:** {it['text']}")
            if key == "investigation_findings" and s["items"]:
                st.dataframe(pd.DataFrame(s["items"]).rename(columns={"time": "Lúc", "author": "Người", "kind": "Loại",
                             "text": "Nội dung", "verified": "Đã xác minh", "verification": "Kết quả xác minh"}),
                             hide_index=True, use_container_width=True)
            if key == "supporting_evidence" and s["items"]:
                st.dataframe(pd.DataFrame(s["items"]), hide_index=True, use_container_width=True)


def _flat(content: dict) -> dict:
    out = {}
    for k, s in content["sections"].items():
        for f in s["fields"]:
            out[f"{s['title']} › {f['label']}"] = f["value"]
        if s.get("rows") is not None:
            out[f"{s['title']} › số dòng"] = len(s["rows"])
    return out


def _flash(msg: str) -> None:
    st.session_state["str_flash"] = msg
    st.rerun()


def render(case_id: str, key: str = "str") -> None:
    svc, strs, user = C.service(), C.str_service(), C.current_user()
    cfg = strs.cfg
    if msg := st.session_state.pop("str_flash", None):
        st.success(msg)
    case = svc.get_case(case_id, user)
    rep = strs.report_of_case(case_id)

    if rep is None:
        st.info("Bản nháp STR được tạo khi hồ sơ đã được lãnh đạo **phê duyệt kết luận STR** và cán bộ được phân công bấm "
                "«Bắt đầu lập STR» (trạng thái «Đang lập STR»). Hệ thống AI không tự lập báo cáo.")
        st.caption(f"Hồ sơ hiện ở «{case['status_label']}», kết luận: {svc.cfg['conclusions'].get(case['conclusion'] or '', '—')}.")
        can = case["status"] == "STR_DRAFTING" and case["assignee_id"] == user and svc.role(user) in cfg["edit_roles"]
        if case["status"] == "STR_DRAFTING" and not can:
            st.caption("Chỉ cán bộ điều tra được phân công hồ sơ mới tạo được bản nháp.")
        if can and st.button("📝 " + cfg["labels"]["create"], type="primary", key=f"{key}_create"):
            with st.spinner("Đang tổng hợp giao dịch, tài khoản, mạng lưới, dấu hiệu từ hồ sơ…"):
                try:
                    rid = strs.create_report(user, case_id, C.str_evidence(case))
                except (PermissionDenied, WorkflowError) as e:
                    st.error(str(e))
                    return
            _flash(f"Đã tạo {rid} (v1). Các trường hệ thống không có dữ liệu được đánh dấu «chưa đầy đủ».")
        return

    rid = rep["report_id"]
    comp = rep["content"]["completeness"]
    st.markdown(f"#### {rid} · hồ sơ {rep['case_id']} · {rep['status_label']}")
    m = st.columns(2)
    m[0].metric("Phiên bản", f"v{rep['current_version']}")
    m[1].metric("Đủ trường bắt buộc", f"{comp['filled']}/{comp['required']}")
    st.caption(f"SHA-256 nội dung phiên bản hiện tại: `{rep['sha256']}`")
    progress(rep["status"], cfg["statuses"])
    if rep.get("submitted_ref"):
        st.info(f"Mã nộp **MÔ PHỎNG**: `{rep['submitted_ref']}` — hệ thống không gửi báo cáo tới NHNN hay cơ quan nào.")

    checks = strs.audit_check(rid)
    errs = [c for c in checks if not c["ok"] and c["severity"] == "error"]
    with st.expander(f"Kiểm tra báo cáo — {'❌ ' + str(len(errs)) + ' lỗi chặn trình duyệt' if errs else '✅ không có lỗi chặn'}",
                     expanded=bool(errs)):
        for c in checks:
            icon = "✅" if c["ok"] else ("❌" if c["severity"] == "error" else "⚠️")
            st.markdown(f"{icon} **{c['check']}** — {c['message']}")

    t = st.tabs(["Nội dung", "Chỉnh sửa", "Rà soát & phê duyệt", "Phiên bản", "Xuất file"])
    with t[0]:
        show_content(rep["content"])
    with t[1]:
        if strs.can_edit(user, rid):
            with st.form(f"{key}_edit"):
                st.caption("Hệ thống không có dữ liệu KYC (tên, giấy tờ, địa chỉ) và không tự viết nhận định — cán bộ nhập. "
                           "Mỗi lần lưu tạo một phiên bản mới.")
                vals = {}
                for f in cfg["manual_fields"]:
                    cur = rep["content"]["manual"].get(f["key"]) or ""
                    lab = f["label"] + (" *" if f["required"] else "")
                    vals[f["key"]] = (st.text_area(lab, cur, height=90) if f["key"] in ("narrative", "suspicion_reason", "actions_taken")
                                      else st.text_input(lab, cur))
                note = st.text_input("Ghi chú thay đổi", placeholder="Ví dụ: bổ sung KYC theo hồ sơ chi nhánh")
                if st.form_submit_button("💾 " + cfg["labels"]["edit"], type="primary"):
                    try:
                        v = strs.edit(user, rid, vals, note)
                        _flash(f"Đã lưu phiên bản v{v}.")
                    except (PermissionDenied, WorkflowError) as e:
                        st.error(str(e))
            if st.button("🔄 " + cfg["labels"]["refresh"], key=f"{key}_refresh",
                         help="Dựng lại 11 nhóm từ hồ sơ hiện tại (ghi chú, bằng chứng, giao dịch mới), giữ nguyên trường nhập tay."):
                try:
                    v = strs.refresh(user, rid, C.str_evidence(case), "Cập nhật dữ liệu từ hồ sơ")
                    _flash(f"Đã cập nhật từ hồ sơ — phiên bản v{v}.")
                except (PermissionDenied, WorkflowError) as e:
                    st.error(str(e))
        else:
            st.caption("Chỉ cán bộ điều tra được phân công sửa được, và chỉ khi báo cáo ở «Bản nháp» "
                       "(người rà soát / phê duyệt trả về để sửa).")
    with t[2]:
        acts = strs.available_actions(user, rid)
        if not acts:
            st.caption(f"Vai trò của bạn không có bước nào ở trạng thái «{rep['status_label']}» "
                       "(hoặc bạn đã lập / rà soát báo cáo này — nguyên tắc nhiều mắt).")
        for a in acts:
            with st.form(f"{key}_{a['action']}"):
                st.markdown(f"**{a['label']}**" + (" · cần qua kiểm tra báo cáo" if a["gate"] else ""))
                reason = st.text_area("Lý do / nhận xét" + (" *" if a["requires_reason"] else ""), height=70,
                                      key=f"{key}_{a['action']}_r") if a["requires_reason"] or a["action"] != "archive" else None
                if a["action"] == "submit_simulated":
                    st.warning("MÔ PHỎNG: chỉ đổi trạng thái và sinh mã nộp giả lập. Không có dữ liệu nào được gửi ra ngoài.")
                if st.form_submit_button(a["label"], type="primary" if a["action"] in ("approve", "review_pass") else "secondary",
                                         disabled=a["gate"] and bool(errs)):
                    try:
                        to = strs.act(user, rid, a["action"], reason)
                        _flash(f"{a['label']} → {cfg['statuses'][to]}.")
                    except (PermissionDenied, WorkflowError) as e:
                        st.error(str(e))
        if rep["reviews"]:
            st.dataframe(pd.DataFrame([{"Lúc": x["created_at"].replace("T", " "), "Bước": X.STAGE.get(x["stage"], x["stage"]),
                                        "Quyết định": x["decision_label"], "Người": C.user_label(svc, x["user_id"]),
                                        "Phiên bản": f"v{x['version']}", "Lý do": x["reason"] or ""} for x in rep["reviews"]]),
                         hide_index=True, use_container_width=True)
    with t[3]:
        st.dataframe(pd.DataFrame([{"Phiên bản": f"v{v['version']}", "Lúc": v["created_at"].replace("T", " "),
                                    "Người sửa": C.user_label(svc, v["edited_by"]), "Ghi chú": v["change_note"] or "",
                                    "SHA-256": v["sha256"][:16]} for v in rep["versions"]]), hide_index=True, use_container_width=True)
        if len(rep["versions"]) > 1:
            vs = [v["version"] for v in rep["versions"]]
            c1, c2 = st.columns(2)
            a = c1.selectbox("So sánh từ", vs, index=len(vs) - 2, format_func=lambda v: f"v{v}", key=f"{key}_va")
            b = c2.selectbox("đến", vs, index=len(vs) - 1, format_func=lambda v: f"v{v}", key=f"{key}_vb")
            fa, fb = _flat(strs.version_content(rid, a)), _flat(strs.version_content(rid, b))
            diff = [{"Trường": k, f"v{a}": fa.get(k), f"v{b}": fb.get(k)} for k in dict.fromkeys([*fa, *fb]) if fa.get(k) != fb.get(k)]
            st.dataframe(pd.DataFrame(diff), hide_index=True, use_container_width=True) if diff else st.caption("Không khác nhau.")
    with t[4]:
        st.caption("Mọi file mang Mã hồ sơ · Mã báo cáo · phiên bản · băm nội dung. Mỗi lần tạo file được ghi nhật ký xuất "
                   "(chỉ ghi thêm). Gói ZIP gồm báo cáo, 4 phụ lục và tệp bằng chứng kèm manifest SHA-256.")
        fmt = st.radio("Định dạng", ["DOCX", "PDF", "Gói ZIP (DOCX + PDF + phụ lục + bằng chứng)"], horizontal=True, key=f"{key}_fmt")
        if st.button("Tạo file", key=f"{key}_make"):
            r, cs, users = C.report_bundle(svc, strs, rid, user)
            png = net_png(r["content"])
            try:
                if fmt == "DOCX":
                    data, name, mime = X.to_docx(r, cs, users, png), f"{rid}_v{r['current_version']}.docx", \
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                elif fmt == "PDF":
                    data, name, mime = X.to_pdf(r, cs, users, png), f"{rid}_v{r['current_version']}.pdf", "application/pdf"
                else:
                    att = {e["evidence_id"]: svc.evidence_content(user, cs["case_id"], e["evidence_id"]) for e in cs["evidence"]}
                    try:
                        pdf = X.to_pdf(r, cs, users, png)
                    except X.ExportUnavailable:
                        pdf = None
                    data = X.package_zip(r, cs, users, att, png, X.to_docx(r, cs, users, png), pdf)
                    name, mime = f"{rid}_v{r['current_version']}_package.zip", "application/zip"
            except X.ExportUnavailable as e:
                st.error(str(e))
                return
            sha = strs.record_export(user, rid, {"DOCX": "DOCX", "PDF": "PDF"}.get(fmt, "ZIP"), data)
            st.session_state[f"{key}_file"] = (data, name, mime, sha)
        if f := st.session_state.get(f"{key}_file"):
            data, name, mime, sha = f
            if name.startswith(rid):
                st.download_button(f"⬇️ Tải {name} ({len(data) / 1024:.0f} KB)", data, file_name=name, mime=mime, key=f"{key}_dl")
                st.caption(f"SHA-256 của file: `{sha}`")
        if rep["exports"]:
            st.dataframe(pd.DataFrame([{"Lúc": x["created_at"].replace("T", " "), "Định dạng": x["format"],
                                        "Phiên bản": f"v{x['version']}", "Người": C.user_label(svc, x["user_id"]),
                                        "Kích thước": x["size"], "SHA-256": x["sha256"][:16]} for x in rep["exports"]]),
                         hide_index=True, use_container_width=True)
