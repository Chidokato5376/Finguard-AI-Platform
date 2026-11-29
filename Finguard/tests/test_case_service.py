"""FA 2.0 Phase 6 — quản lý hồ sơ: kịch bản A–H của đặc tả + RBAC, nhiều mắt, gộp/tách, nhật ký chỉ-ghi-thêm."""

from __future__ import annotations

import sqlite3

import pytest

from src.cases import CaseService, PermissionDenied, WorkflowError

KEY = "B1_a|B2_b|2022-09-13T10:00|1000.00"


@pytest.fixture
def svc(tmp_path):
    return CaseService(tmp_path / "cases.sqlite")


def _alert(svc, key=KEY):
    return svc.register_alert("system", key, account_id="B1_a", counterparty_id="B2_b", amount=1000.0,
                              currency="USD", score=0.9995, level="critical", model="GBDT28+DRRE")


def _to_review(svc, case_id, conclusion="STR", investigator="u_inv1"):
    svc.act("u_mgr", case_id, "start_assessment")
    svc.act("u_mgr", case_id, "assign", assignee=investigator, reason="theo tải")
    svc.act(investigator, case_id, "start_investigation")
    svc.act(investigator, case_id, "complete_investigation", conclusion=conclusion, findings="Đối chiếu KYC: không phù hợp")
    svc.act(investigator, case_id, "submit_review")


def _status(svc, case_id):
    return svc.get_case(case_id)["status"]


# ---------------------------------------------------------------- kịch bản A–H
def test_A_ho_so_tu_canh_bao_ai(svc):
    alert = _alert(svc)
    cid = svc.create_case("system", "INTERNAL_DETECTION", "Cảnh báo 🔴", alert_ids=[alert], accounts=["B1_a", "B2_b"],
                          tx_keys=[KEY], priority="Khẩn")
    c = svc.get_case(cid)
    assert c["status"] == "NEW" and c["created_by"] == "system" and [a["alert_id"] for a in c["alerts"]] == [alert]
    assert c["due_date"] is not None  # SLA 3 ngày làm việc theo cấu hình
    with pytest.raises(PermissionDenied, match="AI"):
        svc.act("system", cid, "start_assessment")
    assert svc.available_actions("system", cid) == []


def test_B_ho_so_tu_yeu_cau_co_quan_nha_nuoc(svc):
    cid = svc.create_case("u_inv1", "EXTERNAL_REQUEST", "Yêu cầu cung cấp thông tin", source_ref="CV-123/C03",
                          due_date="2026-12-05", accounts=["B9_x"],
                          source_detail={"Cơ quan": "Cơ quan điều tra (mô phỏng)", "Loại yêu cầu": "Rà soát"})
    c = svc.get_case(cid)
    assert c["source_type"] == "EXTERNAL_REQUEST" and c["source_ref"] == "CV-123/C03" and c["due_date"] == "2026-12-05"
    with pytest.raises(PermissionDenied):
        svc.create_case("u_branch", "EXTERNAL_REQUEST", "x")


def test_C_can_bo_tao_thu_cong_khong_can_ai(svc):
    cid = svc.create_case("u_inv2", "MANUAL_REFERRAL", "Rà soát định kỳ khách hàng rủi ro cao", accounts=["B3_c"])
    c = svc.get_case(cid)
    assert c["alerts"] == [] and c["status"] == "NEW"
    bid = svc.create_case("u_branch", "BRANCH_REFERRAL", "Khách chuyển nhiều lệnh bất thường", accounts=["B4_d"])
    assert svc.get_case(bid)["source_type"] == "BRANCH_REFERRAL"


def test_D_E_F_G_dieu_tra_ra_soat_tra_lai_bo_sung_phe_duyet(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Vụ việc D–G", accounts=["B1_a"])
    _to_review(svc, cid)                                                    # D
    assert _status(svc, cid) == "PENDING_REVIEW"
    with pytest.raises(WorkflowError, match="lý do"):
        svc.act("u_rev", cid, "review_return")
    svc.act("u_rev", cid, "review_return", reason="Thiếu sao kê 3 tháng")    # E
    assert _status(svc, cid) == "RETURNED"
    svc.act("u_inv1", cid, "resume_investigation")                          # F
    svc.add_note("u_inv1", cid, "Đã bổ sung sao kê", kind="Bằng chứng đính kèm")
    svc.act("u_inv1", cid, "complete_investigation", conclusion="STR", findings="Có cơ sở nghi ngờ")
    svc.act("u_inv1", cid, "submit_review")
    svc.act("u_rev", cid, "review_pass", reason="Đủ căn cứ")
    assert _status(svc, cid) == "PENDING_APPROVAL"
    svc.act("u_mgr", cid, "approve", reason="Đồng ý lập STR")               # G
    assert _status(svc, cid) == "APPROVED"
    svc.act("u_inv1", cid, "start_str_draft")
    # Phase 7: không xác nhận "đã báo cáo" trực tiếp được — phải qua vòng duyệt báo cáo STR
    with pytest.raises(WorkflowError, match="Báo cáo STR"):
        svc.act("u_mgr", cid, "mark_reported", reason="Gửi qua cổng báo cáo (mô phỏng)")
    from src.reporting import STRService
    strs = STRService(svc)
    rid = strs.create_report("u_inv1", cid, {"transactions": [{
        "tx_key": "k", "time": "2022-09-13T10:00:00", "from_account": "B1_a", "to_account": "B2_b", "amount": 1000.0,
        "currency": "US Dollar", "score": 0.99, "level": "critical", "in_case": True}]})
    strs.edit("u_inv1", rid, {"subject_name": "Đối tượng A (minh họa)", "subject_id": "001200300400",
                              "subject_address": "Hà Nội (minh họa)", "narrative": "x" * 60, "suspicion_reason": "y" * 40})
    for user, action in [("u_inv1", "submit_for_review"), ("u_rev", "review_pass"), ("u_mgr", "approve"),
                         ("u_mgr", "mark_ready"), ("u_mgr", "submit_simulated"), ("u_mgr", "archive")]:
        strs.act(user, rid, action, "ok")
    c = svc.get_case(cid)
    assert c["status"] == "CLOSED"
    assert [h["to_status"] for h in c["history"]] == [
        "NEW", "INITIAL_ASSESSMENT", "ASSIGNED", "UNDER_INVESTIGATION", "INVESTIGATION_COMPLETED", "PENDING_REVIEW",
        "RETURNED", "UNDER_INVESTIGATION", "INVESTIGATION_COMPLETED", "PENDING_REVIEW", "PENDING_APPROVAL", "APPROVED",
        "STR_DRAFTING", "REPORTED", "CLOSED"]
    assert [a["decision"] for a in c["approvals"]] == ["approve", "mark_reported"]
    assert [d["stage"] for d in c["decisions"]] == ["investigator", "reviewer", "investigator", "reviewer"]


def test_H_dong_khong_lap_str(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Vụ việc H", accounts=["B1_a"])
    _to_review(svc, cid, conclusion="NO_STR")
    svc.act("u_rev", cid, "review_pass", reason="Kết luận hợp lý")
    svc.act("u_mgr", cid, "approve", reason="Đồng ý không lập STR")
    assert "start_str_draft" not in {a["action"] for a in svc.available_actions("u_inv1", cid)}
    with pytest.raises(WorkflowError):
        svc.act("u_inv1", cid, "start_str_draft")
    svc.act("u_mgr", cid, "close_approved", reason="Không đủ cơ sở")
    assert _status(svc, cid) == "CLOSED"


def test_dong_ngay_o_danh_gia_ban_dau(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Báo động giả", accounts=["B1_a"])
    svc.act("u_rev", cid, "start_assessment")
    svc.act("u_rev", cid, "close_no_action", reason="Giao dịch lương định kỳ đã xác minh")
    assert _status(svc, cid) == "CLOSED"


# ---------------------------------------------------------------- RBAC & nhiều mắt
def test_rbac_o_tang_xu_ly(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "RBAC", accounts=["B1_a"])
    svc.act("u_mgr", cid, "start_assessment")
    with pytest.raises(PermissionDenied):
        svc.act("u_branch", cid, "assign", assignee="u_inv1")
    with pytest.raises(PermissionDenied):
        svc.act("u_admin", cid, "assign", assignee="u_inv1")
    with pytest.raises(WorkflowError, match="cán bộ điều tra"):
        svc.act("u_mgr", cid, "assign", assignee="u_rev")
    svc.act("u_mgr", cid, "assign", assignee="u_inv1")
    with pytest.raises(PermissionDenied, match="phân công"):
        svc.act("u_inv2", cid, "start_investigation")
    with pytest.raises(PermissionDenied):
        svc.add_note("u_inv2", cid, "không phải hồ sơ của tôi")
    svc.act("u_inv1", cid, "start_investigation")
    svc.act("u_inv1", cid, "complete_investigation", conclusion="STR", findings="x")
    svc.act("u_inv1", cid, "submit_review")
    with pytest.raises(WorkflowError, match="Chờ rà soát"):
        svc.act("u_mgr", cid, "approve", reason="bỏ qua rà soát")  # không bỏ qua được bước rà soát
    svc.act("u_rev", cid, "review_pass", reason="ok")
    for user in ("u_rev", "u_admin", "u_inv1", "system"):
        with pytest.raises(PermissionDenied):
            svc.act(user, cid, "approve", reason="tự duyệt")


def test_nguoi_ket_luan_khong_tu_ra_soat_ke_ca_khi_doi_vai_tro(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Nhiều mắt", accounts=["B1_a"])
    _to_review(svc, cid)
    svc.set_user("u_admin", "u_inv1", role="reviewer")
    with pytest.raises(PermissionDenied, match="tự rà soát"):
        svc.act("u_inv1", cid, "review_pass", reason="tự duyệt")
    svc.act("u_rev", cid, "review_pass", reason="ok")
    svc.set_user("u_admin", "u_rev", role="approver")
    with pytest.raises(PermissionDenied, match="phê duyệt"):
        svc.act("u_rev", cid, "approve", reason="tự duyệt")


def test_khong_co_duong_nao_de_ai_phe_duyet(svc):
    assert all(t.get("human_only") for t in svc.cfg["transitions"])
    assert all("system" not in t["roles"] for t in svc.cfg["transitions"]
               if t["action"] in ("approve", "reject", "close_approved", "mark_reported", "complete_investigation"))
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "AI", accounts=["B1_a"])
    _to_review(svc, cid)
    svc.act("u_rev", cid, "review_pass", reason="ok")
    assert svc.available_actions("system", cid) == []


def test_quan_tri_khong_xu_ly_ho_so_va_khong_tu_doi_vai_tro(svc):
    with pytest.raises(PermissionDenied):
        svc.create_case("u_admin", "MANUAL_REFERRAL", "x")
    with pytest.raises(WorkflowError):
        svc.set_user("u_admin", "u_admin", role="approver")
    with pytest.raises(PermissionDenied):
        svc.set_user("u_mgr", "u_inv1", role="approver")


# ---------------------------------------------------------------- cảnh báo, chuyển, gộp, tách
def test_canh_bao_chi_thuoc_mot_ho_so_dang_mo(svc):
    alert = _alert(svc)
    a = svc.create_case("system", "INTERNAL_DETECTION", "A", alert_ids=[alert])
    with pytest.raises(WorkflowError, match="gộp"):
        svc.create_case("u_inv1", "MANUAL_REFERRAL", "trùng", alert_ids=[alert])
    svc.act("u_rev", a, "start_assessment")
    svc.act("u_rev", a, "close_no_action", reason="báo động giả")
    b = svc.create_case("u_inv1", "MANUAL_REFERRAL", "mở lại sau khi đóng", alert_ids=[alert])
    assert svc.open_case_of_alert(alert) == b


def test_chuyen_can_bo(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Chuyển", accounts=["B1_a"])
    svc.act("u_mgr", cid, "start_assessment")
    svc.act("u_mgr", cid, "assign", assignee="u_inv1")
    with pytest.raises(WorkflowError, match="lý do"):
        svc.reassign("u_mgr", cid, "u_inv2", "")
    svc.reassign("u_mgr", cid, "u_inv2", "Cán bộ 01 nghỉ phép")
    c = svc.get_case(cid)
    assert c["assignee_id"] == "u_inv2" and c["status"] == "ASSIGNED"
    assert [a["ended_at"] is not None for a in c["assignments"]] == [True, False]
    with pytest.raises(PermissionDenied):
        svc.act("u_inv1", cid, "start_investigation")


def test_gop_ho_so_trung(svc):
    alert = _alert(svc)
    a = svc.create_case("system", "INTERNAL_DETECTION", "Cảnh báo", alert_ids=[alert], accounts=["B1_a"], tx_keys=[KEY])
    b = svc.create_case("u_branch", "BRANCH_REFERRAL", "Chi nhánh báo cùng khách", accounts=["B1_a", "B7_z"])
    with pytest.raises(PermissionDenied):
        svc.merge("u_inv1", a, b, "trùng")
    svc.merge("u_mgr", a, b, "Cùng khách hàng B1_a")
    ca, cb = svc.get_case(a), svc.get_case(b)
    assert ca["status"] == "CLOSED" and ca["merged_into"] == b
    assert set(cb["accounts"]) == {"B1_a", "B7_z"} and cb["tx_keys"] == [KEY]
    assert svc.open_case_of_alert(alert) == b
    with pytest.raises(WorkflowError):
        svc.merge("u_mgr", a, b, "lại")


def test_tach_ho_so(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Hai nhóm", accounts=["B1_a", "B2_b", "B3_c"], tx_keys=[KEY])
    with pytest.raises(WorkflowError, match="Không thuộc"):
        svc.split("u_mgr", cid, "Nhóm 2", "tách", accounts=["B9_q"])
    child = svc.split("u_mgr", cid, "Nhóm 2", "Hai mạng lưới độc lập", accounts=["B3_c"])
    assert svc.get_case(child)["parent_case_id"] == cid and svc.get_case(child)["accounts"] == ["B3_c"]
    assert svc.get_case(cid)["accounts"] == ["B1_a", "B2_b"]


# ---------------------------------------------------------------- ghi chú, bằng chứng, xem, nhật ký
def test_ghi_chu_bang_chung_xac_minh(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Ghi chú", accounts=["B1_a"])
    svc.act("u_mgr", cid, "start_assessment")
    svc.act("u_mgr", cid, "assign", assignee="u_inv1")
    nid = svc.add_note("u_inv1", cid, "Cần xác minh chủ tài khoản", kind="Cần xác minh", refs=[KEY])
    ev = svc.add_evidence("u_inv1", cid, "sao_ke.csv", b"a,b\n1,2\n", note_id=nid)
    assert ev["size"] == 8 and len(ev["sha256"]) == 64
    assert svc.evidence_content("u_inv1", cid, ev["evidence_id"]) == b"a,b\n1,2\n"
    svc.verify_note("u_rev", cid, nid, "Đã đối chiếu KYC")
    n = svc.get_case(cid)["notes"][0]
    assert n["verified_by"] == "u_rev" and n["refs"] == [KEY]
    with pytest.raises(WorkflowError):
        svc.verify_note("u_rev", cid, nid, "lại")


def test_quyen_xem_ho_so(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Xem", accounts=["B1_a"])
    assert [c["case_id"] for c in svc.list_cases("u_inv2")] == []
    with pytest.raises(PermissionDenied):
        svc.get_case(cid, user="u_inv2")
    assert [c["case_id"] for c in svc.list_cases("u_rev")] == [cid]
    assert svc.get_case(cid, user="u_inv1")["case_id"] == cid


def test_nhat_ky_co_gia_tri_truoc_sau_va_khong_sua_xoa_duoc(svc):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Nhật ký", accounts=["B1_a"])
    _to_review(svc, cid)
    svc.act("u_rev", cid, "review_pass", reason="ok")
    svc.act("u_mgr", cid, "approve", reason="ok")
    rows = svc.audit("u_admin", cid)
    status = [r for r in rows if r["field"] == "status"]
    assert any(r["prev_value"] == "NEW" and r["new_value"] == "INITIAL_ASSESSMENT" and r["user_id"] == "u_mgr"
               for r in status)
    assert any(r["field"] == "assignee_id" and r["prev_value"] is None and r["new_value"] == "u_inv1" for r in rows)
    assert any(r["field"] == "status" and r["new_value"] == "APPROVED" and r["reason"] == "ok" for r in rows)
    for sql in ("UPDATE audit_log SET new_value='x'", "DELETE FROM audit_log",
                "UPDATE case_status_history SET to_status='CLOSED'", "DELETE FROM case_status_history",
                "UPDATE approval_records SET reason='x'", "DELETE FROM approval_records"):
        with pytest.raises(sqlite3.DatabaseError):
            svc.conn.execute(sql)
    with pytest.raises(PermissionDenied):
        svc.audit("u_inv2")


def test_du_lieu_ben_vung_qua_lan_mo_lai(tmp_path):
    path = tmp_path / "persist.sqlite"
    cid = CaseService(path).create_case("u_inv1", "MANUAL_REFERRAL", "Bền vững", accounts=["B1_a"])
    again = CaseService(path)
    assert again.get_case(cid)["title"] == "Bền vững" and len(again.users()) == 7
