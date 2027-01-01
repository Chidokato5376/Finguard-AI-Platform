"""FA 2.0 Phase 7 — báo cáo STR: bản nháp từ hồ sơ, đánh dấu thiếu, vòng duyệt nhiều mắt, phiên bản chỉ-ghi-thêm,
kiểm tra báo cáo, xuất DOCX / PDF / ZIP, nộp MÔ PHỎNG."""

from __future__ import annotations

import io
import json
import socket
import sqlite3
import zipfile

import pytest

from src.cases import CaseService, PermissionDenied, WorkflowError
from src.reporting import STRService
from src.reporting import export as X
from src.reporting.service import content_hash

EV = {
    "transactions": [
        {"tx_key": "k1", "time": "2022-09-13T10:00:00", "from_account": "B1_a", "to_account": "B2_b", "amount": 9500.0,
         "currency": "US Dollar", "score": 0.999, "level": "critical", "in_case": True},
        {"tx_key": "k2", "time": "2022-09-13T10:40:00", "from_account": "B2_b", "to_account": "B3_c", "amount": 9300.0,
         "currency": "US Dollar", "score": 0.97, "level": "medium", "in_case": False}],
    "accounts": [{"account_id": "B1_a", "bank": "B1", "n_tx": 4, "n_alerts": 2, "max_score": 0.999, "found": True}],
    "network": {"edges": [{"src": "B1_a", "dst": "B2_b", "amount": 9500.0, "count": 1},
                          {"src": "B2_b", "dst": "B3_c", "amount": 9300.0, "count": 1}],
                "subgraphs": [{"id": "SG-1", "pattern": "RELAY", "accounts": 3, "nri": 0.8}]},
    "indicators": [{"source": "model", "text": "Số tiền lớn bất thường so với lịch sử"}],
    "data_basis": "AMLWorld (mô phỏng) — dữ liệu kiểm thử",
}
KYC = {"subject_name": "Đối tượng A (minh họa)", "subject_id": "001200300400", "subject_address": "Hà Nội (minh họa)",
       "narrative": "Tài khoản nhận 9.500 USD rồi chuyển gần như toàn bộ sang tài khoản khác sau 40 phút.",
       "suspicion_reason": "Chuyển tiếp nhanh, không rõ mục đích kinh tế."}


@pytest.fixture
def env(tmp_path):
    cs = CaseService(tmp_path / "c.sqlite")
    cid = cs.create_case("u_inv1", "MANUAL_REFERRAL", "Hồ sơ STR", accounts=["B1_a", "B2_b"])
    cs.act("u_mgr", cid, "start_assessment")
    cs.act("u_mgr", cid, "assign", assignee="u_inv1", reason="x")
    cs.act("u_inv1", cid, "start_investigation")
    cs.add_note("u_inv1", cid, "Tiền vào rồi ra trong 40 phút", kind="Nhận định")
    cs.act("u_inv1", cid, "complete_investigation", conclusion="STR", findings="Chuyển tiếp nhanh qua 3 tài khoản.")
    cs.act("u_inv1", cid, "submit_review")
    cs.act("u_rev", cid, "review_pass", reason="Đạt")
    cs.act("u_mgr", cid, "approve", reason="Đồng ý lập STR")
    cs.act("u_inv1", cid, "start_str_draft")
    return cs, STRService(cs), cid


def _ready(strs, rid):
    strs.edit("u_inv1", rid, KYC, "Bổ sung KYC")
    for user, action in [("u_inv1", "submit_for_review"), ("u_rev", "review_pass"), ("u_mgr", "approve")]:
        strs.act(user, rid, action, "ok")


# ---------------------------------------------------------------- Task 1: bản nháp từ hồ sơ, không suy diễn
def test_chi_lap_ban_nhap_khi_ho_so_dang_lap_str(tmp_path):
    cs = CaseService(tmp_path / "c.sqlite")
    cid = cs.create_case("u_inv1", "MANUAL_REFERRAL", "Chưa duyệt", accounts=["B1_a"])
    cs.act("u_mgr", cid, "start_assessment")
    cs.act("u_mgr", cid, "assign", assignee="u_inv1", reason="x")
    with pytest.raises(WorkflowError, match="Đang lập STR"):
        STRService(cs).create_report("u_inv1", cid, EV)


def test_ban_nhap_du_11_nhom_va_danh_dau_thieu_khong_tu_dien(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    r = strs.get(rid)
    c = r["content"]
    assert list(c["sections"]) == list(strs.cfg["sections"])            # đủ 11 nhóm, đúng thứ tự
    missing = {m["key"] for m in c["completeness"]["missing"]}
    assert {"subject_name", "subject_id", "subject_address", "narrative", "suspicion_reason"} <= missing
    f = {x["key"]: x for s in c["sections"].values() for x in s["fields"]}
    assert f["subject_name"]["value"] is None and f["subject_name"]["missing"]   # KHÔNG tự điền KYC
    assert f["case_id"]["value"] == cid and f["conclusion"]["value"].startswith("Có cơ sở")
    assert f["findings"]["value"] == "Chuyển tiếp nhanh qua 3 tài khoản."
    assert len(c["sections"]["related_transactions"]["rows"]) == 2
    flow = {x["account_id"]: x for x in c["sections"]["fund_flow_analysis"]["rows"]}
    assert flow["B2_b"]["total_in"] == 9500.0 and flow["B2_b"]["total_out"] == 9300.0
    assert r["status"] == "DRAFT" and r["current_version"] == 1


def test_thieu_bang_chung_giao_dich_bi_danh_dau(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, {})
    c = strs.get(rid)["content"]
    assert c["sections"]["related_transactions"]["fields"][0]["missing"]
    checks = {x["check"]: x for x in strs.audit_check(rid)}
    assert not checks["missing_evidence_transactions"]["ok"]
    assert "label" not in json.dumps(c["sections"]["related_transactions"]["rows"])


def test_chi_can_bo_duoc_phan_cong_lap_va_ai_khong_lap(env):
    cs, strs, cid = env
    for u in ("system", "u_inv2", "u_rev", "u_mgr"):
        with pytest.raises(PermissionDenied):
            strs.create_report(u, cid, EV)
    rid = strs.create_report("u_inv1", cid, EV)
    with pytest.raises(WorkflowError, match="đã có báo cáo"):
        strs.create_report("u_inv1", cid, EV)
    assert rid.startswith("STR-")


# ---------------------------------------------------------------- Task 2: rà soát, phê duyệt, phiên bản
def test_vong_duyet_day_du_va_nop_mo_phong(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    with pytest.raises(WorkflowError, match="chưa qua kiểm tra"):
        strs.act("u_inv1", rid, "submit_for_review", "đã kiểm tra")   # còn thiếu KYC → chặn
    _ready(strs, rid)
    assert strs.get(rid)["status"] == "APPROVED"
    strs.act("u_mgr", rid, "mark_ready")
    strs.act("u_mgr", rid, "submit_simulated", "Nộp mô phỏng")
    r = strs.get(rid)
    assert r["status"] == "SUBMITTED_SIM" and r["submitted_ref"].startswith("SIM-")
    assert cs.get_case(cid)["status"] == "REPORTED"                   # hồ sơ đổi trạng thái cùng giao dịch CSDL
    strs.act("u_mgr", rid, "archive")
    assert strs.get(rid)["status"] == "ARCHIVED" and cs.get_case(cid)["status"] == "CLOSED"
    assert [x["stage"] for x in strs.get(rid)["reviews"]] == ["investigator", "reviewer", "approver", "submission",
                                                              "submission", "submission"]


def test_tra_ve_de_sua_tao_phien_ban_moi_va_phai_duyet_lai(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    strs.edit("u_inv1", rid, KYC)
    strs.act("u_inv1", rid, "submit_for_review", "ok")
    with pytest.raises(WorkflowError, match="Bản nháp"):
        strs.edit("u_inv1", rid, {"actions_taken": "Tạm hoãn giao dịch"})   # đang rà soát: không sửa được
    with pytest.raises(WorkflowError, match="lý do"):
        strs.act("u_rev", rid, "review_return")
    strs.act("u_rev", rid, "review_return", "Bổ sung biện pháp đã áp dụng")
    v = strs.edit("u_inv1", rid, {"actions_taken": "Tạm hoãn giao dịch 3 ngày"}, "Bổ sung biện pháp")
    assert v == 3 and strs.get(rid)["status"] == "DRAFT"
    strs.act("u_inv1", rid, "submit_for_review", "ok")
    strs.act("u_rev", rid, "review_pass", "Đạt")
    strs.act("u_mgr", rid, "approval_return", "Sửa mô tả")
    strs.edit("u_inv1", rid, {"narrative": KYC["narrative"] + " Đã đối chiếu sao kê."})
    strs.act("u_inv1", rid, "submit_for_review", "ok")
    with pytest.raises(WorkflowError):
        strs.act("u_mgr", rid, "approve", "x")                        # chưa qua rà soát lại phiên bản mới
    strs.act("u_rev", rid, "review_pass", "Đạt")
    strs.act("u_mgr", rid, "approve", "Duyệt")
    r = strs.get(rid)
    assert r["current_version"] == 4 and [v["version"] for v in r["versions"]] == [1, 2, 3, 4]
    assert strs.version_content(rid, 1)["manual"]["subject_name"] is None       # bản cũ còn nguyên
    assert all(c["ok"] for c in strs.audit_check(rid) if c["check"] == "version")


def test_nhieu_mat_tren_bao_cao(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    strs.edit("u_inv1", rid, KYC)
    strs.act("u_inv1", rid, "submit_for_review", "ok")
    cs.set_user("u_admin", "u_inv1", role="reviewer")                 # đổi vai trò người lập vẫn không tự rà soát
    with pytest.raises(PermissionDenied, match="tự rà soát"):
        strs.act("u_inv1", rid, "review_pass", "tự duyệt")
    strs.act("u_rev", rid, "review_pass", "Đạt")
    cs.set_user("u_admin", "u_rev", role="approver")                  # người rà soát thành lãnh đạo vẫn không phê duyệt
    with pytest.raises(PermissionDenied):
        strs.act("u_rev", rid, "approve", "tự duyệt")
    for u in ("system", "u_inv2", "u_branch", "u_admin"):
        with pytest.raises(PermissionDenied):
            strs.act(u, rid, "approve", "x")
    strs.act("u_mgr", rid, "approve", "Duyệt")


def test_ai_khong_co_buoc_nao(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    assert strs.available_actions("system", rid) == []
    assert not strs.can_edit("system", rid)
    with pytest.raises(PermissionDenied):
        strs.edit("system", rid, KYC)


def test_phien_ban_va_luot_duyet_khong_sua_xoa_duoc(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    _ready(strs, rid)
    strs.record_export("u_mgr", rid, "DOCX", b"x")
    for sql in ("UPDATE str_report_versions SET content='{}'", "DELETE FROM str_report_versions",
                "UPDATE str_report_reviews SET decision='approve'", "DELETE FROM str_report_reviews",
                "DELETE FROM str_exports", "UPDATE str_exports SET sha256='x'"):
        with pytest.raises(sqlite3.DatabaseError, match="chỉ được ghi thêm"):
            cs.conn.execute(sql)
    log = [a["action"] for a in cs.audit("u_mgr", cid)]
    assert {"str_create", "str_edit", "str_submit_for_review", "str_review_pass", "str_approve", "str_export"} <= set(log)


def test_khong_tao_phien_ban_khi_khong_doi(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    strs.edit("u_inv1", rid, KYC)
    with pytest.raises(WorkflowError, match="không thay đổi"):
        strs.edit("u_inv1", rid, KYC)


# ---------------------------------------------------------------- Task 6: kiểm tra báo cáo
def test_kiem_tra_dinh_dang_va_do_dai(env):
    cs, strs, cid = env
    bad = json.loads(json.dumps(EV))
    bad["transactions"][0].update(amount=-5, currency="XYZ", time="13/09/2022", from_account="tài khoản ?")
    rid = strs.create_report("u_inv1", cid, bad)
    strs.edit("u_inv1", rid, {**KYC, "subject_id": "12", "narrative": "ngắn"})
    chk = {c["check"]: c for c in strs.audit_check(rid)}
    msg = chk["format"]["message"]
    assert not chk["format"]["ok"]
    for s in ("số tiền", "tiền tệ", "thời điểm", "mã tài khoản", "Số định danh"):
        assert s in msg
    assert not chk["missing_info_length"]["ok"]
    assert chk["missing_evidence_attachment"]["severity"] == "warning"


def test_kiem_tra_trang_thai_nguoi_phe_duyet_va_bam(env):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    _ready(strs, rid)
    chk = {c["check"]: c for c in strs.audit_check(rid)}
    assert chk["approver_report"]["ok"] and chk["status"]["ok"] and chk["version"]["ok"]
    r = strs.get(rid)
    assert content_hash(r["content"]) == r["sha256"]


def test_tep_bang_chung_bi_thay_doi_bi_phat_hien(env):
    cs, strs, cid = env
    cs.add_evidence("u_inv1", cid, "sao_ke.txt", b"ban goc")
    rid = strs.create_report("u_inv1", cid, EV)
    assert {c["check"]: c for c in strs.audit_check(rid)}["evidence_integrity"]["ok"]
    cs.conn.execute("UPDATE investigation_evidence SET sha256='0000' WHERE case_id=?", (cid,))   # giả lập bị tráo
    assert not {c["check"]: c for c in strs.audit_check(rid)}["evidence_integrity"]["ok"]


# ---------------------------------------------------------------- Task 3: xuất file, liên kết Case ID
def test_xuat_docx_pdf_zip_gan_case_id(env):
    cs, strs, cid = env
    cs.add_evidence("u_inv1", cid, "sao_ke.txt", b"noi dung sao ke")
    rid = strs.create_report("u_inv1", cid, EV)
    _ready(strs, rid)
    r, case = strs.get(rid), cs.get_case(cid)
    users = {u["user_id"]: u["name"] for u in cs.users()}
    png = X.network_png(r["content"]["sections"]["network_diagram"]["edges"], case["accounts"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    dx = X.to_docx(r, case, users, png)
    from docx import Document

    doc = Document(io.BytesIO(dx))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert cid in doc.sections[0].header.paragraphs[0].text and rid in text
    for h in ("Phụ lục A", "Phụ lục B", "Phụ lục C", "Phụ lục D"):
        assert h in text
    assert "KHÔNG phải mẫu biểu chính thức" in text
    if X.font_paths():
        pdf = X.to_pdf(r, case, users, png)
        assert pdf[:5] == b"%PDF-"
    else:  # pragma: no cover
        pdf = None
    z = zipfile.ZipFile(io.BytesIO(X.package_zip(r, case, users, {1: b"noi dung sao ke"}, png, dx, pdf)))
    man = json.loads(z.read(f"{rid}/manifest.json"))
    assert man["case_id"] == cid and man["report_id"] == rid and man["content_sha256"] == r["sha256"]
    att = "attachments/1_sao_ke.txt"
    assert man["attachments_expected"][att] == case["evidence"][0]["sha256"] == man["files"][att]["sha256"]
    import hashlib

    for name, meta in man["files"].items():
        assert hashlib.sha256(z.read(f"{rid}/{name}")).hexdigest() == meta["sha256"]


def test_mau_str_template(env):
    cs, strs, cid = env
    from docx import Document

    doc = Document(io.BytesIO(X.template_docx(strs.cfg)))
    heads = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    assert all(t in heads for t in strs.cfg["sections"].values())


def test_nop_mo_phong_khong_mo_ket_noi_mang(env, monkeypatch):
    cs, strs, cid = env
    rid = strs.create_report("u_inv1", cid, EV)
    _ready(strs, rid)

    def boom(*a, **k):
        raise AssertionError("không được mở kết nối mạng")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    strs.act("u_mgr", rid, "mark_ready")
    strs.act("u_mgr", rid, "submit_simulated", "Nộp mô phỏng")
    assert strs.get(rid)["status"] == "SUBMITTED_SIM"


def test_ho_so_khong_tu_danh_dau_da_bao_cao(env):
    cs, strs, cid = env
    with pytest.raises(WorkflowError, match="Báo cáo STR"):
        cs.act("u_mgr", cid, "mark_reported", reason="gửi")
    assert "mark_reported" not in {a["action"] for a in cs.available_actions("u_mgr", cid)}


def test_ho_so_mo_tu_mang_luoi_khong_co_canh_bao_van_trinh_duyet_duoc(tmp_path):
    """Hồ sơ nội bộ có căn cứ là mạng con: ghi rõ căn cứ ở mục «Cảnh báo liên kết», không chặn vòng duyệt STR."""
    cs = CaseService(tmp_path / "c.sqlite")
    cid = cs.create_case("u_inv1", "INTERNAL_DETECTION", "Mạng con CH-1", accounts=["B1_a"], tx_keys=["k1"],
                         source_ref="CH-1", subgraph_ids=["CH-1"])
    for user, action, kw in [("u_mgr", "start_assessment", {}), ("u_mgr", "assign", {"assignee": "u_inv1", "reason": "x"}),
                             ("u_inv1", "start_investigation", {}),
                             ("u_inv1", "complete_investigation", {"conclusion": "STR", "findings": "Chuyển tiếp nhanh."}),
                             ("u_inv1", "submit_review", {}), ("u_rev", "review_pass", {"reason": "Đạt"}),
                             ("u_mgr", "approve", {"reason": "Đồng ý"}), ("u_inv1", "start_str_draft", {})]:
        cs.act(user, cid, action, **kw)
    strs = STRService(cs)
    rid = strs.create_report("u_inv1", cid, EV)
    field = {x["key"]: x for x in strs.get(rid)["content"]["sections"]["reporting_source"]["fields"]}["alerts"]
    assert "CH-1" in field["value"] and not field["missing"]
    _ready(strs, rid)
    assert strs.get(rid)["status"] == "APPROVED"
