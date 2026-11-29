"""FA 2.0 Phase 8, Task 5 — bảo mật & kiểm soát truy cập: RBAC, truy cập / sửa trái phép, nhật ký, quyền riêng tư dữ liệu,
kiểm tra đầu vào, xử lý lỗi. Bổ sung cho tests/test_case_service.py và tests/test_str_reporting.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.cases import CaseService, PermissionDenied, WorkflowError
from src.reporting import STRService

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def svc(tmp_path):
    return CaseService(tmp_path / "c.sqlite")


def _case(svc, inv="u_inv1"):
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "Hồ sơ", accounts=["B1_a"])
    svc.act("u_mgr", cid, "start_assessment")
    svc.act("u_mgr", cid, "assign", assignee=inv, reason="x")
    return cid


# ---------------------------------------------------------------- truy cập trái phép
def test_khong_xem_duoc_ho_so_bang_chung_bao_cao_khong_thuoc_quyen(svc):
    cid = _case(svc)
    svc.act("u_inv1", cid, "start_investigation")
    ev = svc.add_evidence("u_inv1", cid, "a.txt", b"bi mat")
    for u in ("u_inv2", "u_branch"):
        with pytest.raises(PermissionDenied):
            svc.get_case(cid, u)
        with pytest.raises(PermissionDenied):
            svc.evidence_content(u, cid, ev["evidence_id"])
        assert cid not in {c["case_id"] for c in svc.list_cases(u)}
        with pytest.raises(PermissionDenied):
            svc.audit(u)
    assert svc.evidence_content("u_rev", cid, ev["evidence_id"]) == b"bi mat"


def test_bao_cao_str_khong_xem_duoc_khi_khong_co_quyen(svc):
    cid = _case(svc)
    svc.act("u_inv1", cid, "start_investigation")
    svc.act("u_inv1", cid, "complete_investigation", conclusion="STR", findings="x")
    svc.act("u_inv1", cid, "submit_review")
    svc.act("u_rev", cid, "review_pass", reason="x")
    svc.act("u_mgr", cid, "approve", reason="x")
    svc.act("u_inv1", cid, "start_str_draft")
    strs = STRService(svc)
    rid = strs.create_report("u_inv1", cid, {})
    with pytest.raises(PermissionDenied):
        strs.get(rid, "u_inv2")
    with pytest.raises(PermissionDenied):
        strs.record_export("u_branch", rid, "DOCX", b"x")
    assert strs.list_reports("u_inv2") == []


# ---------------------------------------------------------------- sửa đổi trái phép
def test_tai_khoan_bi_khoa_khong_thao_tac_duoc(svc):
    cid = _case(svc)
    svc.set_user("u_admin", "u_inv1", active=False)
    with pytest.raises(PermissionDenied, match="khóa"):
        svc.act("u_inv1", cid, "start_investigation")
    with pytest.raises(PermissionDenied):
        svc.add_note("u_inv1", cid, "x")


def test_nguoi_dung_khong_ton_tai_va_vai_tro_khong_hop_le(svc):
    with pytest.raises(PermissionDenied):
        svc.create_case("hacker", "MANUAL_REFERRAL", "x")
    with pytest.raises(WorkflowError):
        svc.add_user("u_admin", "u_x", "X", "superuser")
    with pytest.raises(PermissionDenied):
        svc.add_user("u_mgr", "u_x", "X", "approver")        # lãnh đạo không quản lý người dùng


def test_chi_nhanh_khong_sua_duoc_ho_so(svc):
    cid = _case(svc)
    for fn in (lambda: svc.add_note("u_branch", cid, "x"), lambda: svc.reassign("u_branch", cid, "u_inv2", "x"),
               lambda: svc.merge("u_branch", cid, cid, "x"), lambda: svc.act("u_branch", cid, "start_investigation")):
        with pytest.raises(PermissionDenied):
            fn()


# ---------------------------------------------------------------- kiểm tra đầu vào
def test_chuoi_doc_hai_duoc_luu_nguyen_van_khong_thuc_thi(svc):
    evil = "x'); DROP TABLE cases; --"
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", evil, accounts=[evil], description="<script>alert(1)</script>")
    c = svc.get_case(cid)
    assert c["title"] == evil and c["accounts"] == [evil] and "<script>" in c["description"]
    assert svc.conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] == 1   # bảng vẫn còn


def test_gia_tri_ngoai_danh_muc_bi_tu_choi(svc):
    with pytest.raises(WorkflowError):
        svc.create_case("u_inv1", "UNKNOWN_SOURCE", "x")
    with pytest.raises(WorkflowError):
        svc.create_case("u_inv1", "MANUAL_REFERRAL", "x", priority="Siêu khẩn")
    with pytest.raises(WorkflowError):
        svc.create_case("u_inv1", "MANUAL_REFERRAL", "   ")
    cid = _case(svc)
    svc.act("u_inv1", cid, "start_investigation")
    with pytest.raises(WorkflowError):
        svc.act("u_inv1", cid, "complete_investigation", conclusion="MAYBE", findings="x")


# ---------------------------------------------------------------- xử lý lỗi
def test_loi_nghiep_vu_tra_ve_thong_bao_ro_khong_lam_hong_du_lieu(svc):
    with pytest.raises(WorkflowError, match="Không có hồ sơ"):
        svc.get_case("CASE-99999")
    cid = _case(svc)
    with pytest.raises(WorkflowError, match="Không có hành động"):
        svc.act("u_mgr", cid, "delete_everything")
    before = svc.get_case(cid)["status"]
    with pytest.raises(WorkflowError):
        svc.act("u_mgr", cid, "approve", reason="x")       # sai trạng thái
    assert svc.get_case(cid)["status"] == before            # giao dịch CSDL không để lại thay đổi dở dang


# ---------------------------------------------------------------- quyền riêng tư dữ liệu
def test_khong_dua_csdl_ho_so_va_du_lieu_len_git():
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("Không có git")
    assert not [f for f in files if f.endswith((".sqlite", ".sqlite-wal", ".db"))]
    assert not [f for f in files if f.startswith("data/") and not f.endswith((".gitkeep", "README.md"))]
    assert not [f for f in files if f.startswith("models/fa2_phase")]
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "prototype/data/" in ignore
