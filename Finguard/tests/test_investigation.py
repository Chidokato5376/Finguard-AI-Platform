"""FA 2.0 Phase 5 — Investigation Workspace: logic (dòng thời gian, truy vết, bằng chứng, ghi chú) và giao diện.

Chạy trên gói web thật (prototype/bundle/), bỏ qua nếu gói mạng lưới chưa dựng.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROTO = Path(__file__).resolve().parents[1] / "prototype"
sys.path.insert(0, str(PROTO))

import cases as C  # noqa: E402
import core  # noqa: E402
import investigation as I  # noqa: E402

pytestmark = pytest.mark.skipif(not I.available(), reason="chưa dựng prototype/bundle/network/")


@pytest.fixture(scope="module")
def alert():
    df = core.sample()
    r = df[df["level"] == "critical"].sort_values("score_he_thong", ascending=False).iloc[0]
    return {**r.to_dict(), "key": I.tx_key(r["account_id"], r["counterparty_id"], r["timestamp"], r["amount"])}


def test_khoa_giao_dich_trung_dinh_dang_engine():
    e = I.network()["edges"].iloc[0]
    assert I.tx_key(e["account_id"], e["counterparty_id"], e["timestamp"], e["amount"]) == e["key"]


def test_moi_giao_dich_thuoc_mang_con_co_trong_du_lieu_hop_nhat():
    keys = set(I.all_edges()["key"])
    assert set(I.network()["edges"]["key"]) <= keys
    assert I.all_edges()["key"].is_unique


def test_vai_tro_mang_con_khop_giao_dich():
    sid = I.network()["subgraphs"]["id"].iloc[0]
    sg = I.subgraph(sid)
    accounts = set(sg["edges"]["account_id"]) | set(sg["edges"]["counterparty_id"])
    assert set(sg["roles"]) == accounts
    assert len(sg["edges"]) == sg["row"]["n_tx"]


def test_dong_thoi_gian_loc_dung(alert):
    acc = alert["account_id"]
    t = I.timeline([acc])
    assert len(t) and ((t["account_id"] == acc) | (t["counterparty_id"] == acc)).all()
    assert t["timestamp"].is_monotonic_increasing
    hi = I.timeline([acc], min_level="critical")
    assert (hi["level"] == "critical").all()


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_truy_vet_dung_thu_tu_thoi_gian(alert, direction):
    if direction == "backward":   # cần một cảnh báo 🔴 mà tài khoản gửi có khoản tiền vào quan sát được
        df = core.sample()
        crit = df[df["level"] == "critical"].sort_values("score_he_thong", ascending=False)
        alert = next({**r.to_dict()} for _, r in crit.iterrows() if len(I._rows_of(r["account_id"], "counterparty_id")))
    tr = I.trace(alert["account_id"], direction, depth=3, max_hold_hours=72)
    assert len(tr) and tr["hop"].min() == 1
    first = tr[tr["hop"] == 1]
    col = "account_id" if direction == "forward" else "counterparty_id"
    assert (first[col] == alert["account_id"]).all()
    # mỗi giao dịch tầng k > 1 nối với một giao dịch tầng k − 1 qua tài khoản chung, đúng thứ tự & ≤ 72 h
    for r in tr[tr["hop"] > 1].itertuples():
        prev = tr[tr["hop"] == r.hop - 1]
        if direction == "forward":
            ok = prev[(prev["counterparty_id"] == r.account_id) & (prev["timestamp"] < r.timestamp)
                      & (r.timestamp - prev["timestamp"] <= pd.Timedelta(hours=72))]
        else:
            ok = prev[(prev["account_id"] == r.counterparty_id) & (prev["timestamp"] > r.timestamp)
                      & (prev["timestamp"] - r.timestamp <= pd.Timedelta(hours=72))]
        assert len(ok), r


def test_lien_ket_suy_luan_chi_giua_giao_dich_da_cho():
    links = I.network()["links"].head(50)
    edges = I.network()["edges"].set_index("eid")
    keys = edges.loc[links["in_eid"], "key"].tolist() + edges.loc[links["out_eid"], "key"].tolist()
    out = I.inferred_links(keys)
    assert len(out) >= 50
    assert set(out["khoản vào"]) | set(out["khoản ra"]) <= set(keys)
    assert (out["giữ tiền (giờ)"] > 0).all()


def test_tom_tat_bang_chung_du_8_muc_va_co_can_cu(alert):
    ev = I.evidence_summary([alert["account_id"], alert["counterparty_id"]], [alert["key"]], alert)
    assert list(ev) == ["detection_reason", "relevant_transactions", "inflow_evidence", "rapid_transfer_evidence",
                        "outflow_evidence", "network_evidence", "model_explanation", "limitations"]
    known = set(I.all_edges()["key"])
    for item in ev["detection_reason"]:
        assert set(item["keys"]) <= known
    assert any("MÔ PHỎNG" in x for x in ev["limitations"])
    md = I.evidence_markdown(ev, "Kiểm thử")
    assert "## 8. Giới hạn" in md and "không phải bằng chứng pháp lý" in md


def test_xac_suat_tran_khong_ghi_100():
    assert I.prob_text(0.9999) == "≥ 99,5%" and I.prob_text(0.5) == "50,0%"


def test_ghi_chu_qua_dich_vu_ho_so(tmp_path):
    """Phase 6: ghi chú điều tra đi qua CaseService (SQLite) — chi tiết ở tests/test_case_service.py."""
    svc = C.CaseService(tmp_path / "c.sqlite")
    cid = svc.create_case("u_inv1", "MANUAL_REFERRAL", "t", accounts=["B1_a"])
    svc.act("u_mgr", cid, "start_assessment")
    svc.act("u_mgr", cid, "assign", assignee="u_inv1")
    nid = svc.add_note("u_inv1", cid, "Kiểm tra chủ tài khoản", kind=I.NOTE_KINDS[3])
    assert svc.get_case(cid)["notes"][0]["needs_verification"] == 1
    svc.verify_note("u_rev", cid, nid, "Đã đối chiếu KYC")


# ---------------------------------------------------------------- giao diện (Streamlit AppTest)
@pytest.mark.parametrize("focus", [
    {"kind": "alert"}, {"kind": "subgraph"}, {"kind": "account", "id": "B0129_8008D3A70"}, {"kind": "case"}])
def test_trang_workspace_khong_loi(focus):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROTO / "views" / "investigation.py"), default_timeout=180)
    at.session_state["inv_focus"] = focus
    at.session_state["user"] = "u_inv1"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.tabs) == 6


def test_mo_ho_so_tu_mang_luoi_gan_canh_bao_va_khong_tao_trung(tmp_path, monkeypatch):
    """Lỗi tìm thấy khi thử trên máy khác (01/01/2027): hồ sơ mở từ Mạng lưới không có cảnh báo nên không trình duyệt STR
    được, trang không báo đã tạo nên dễ bấm lại thành hồ sơ trùng."""
    from streamlit.testing.v1 import AppTest

    svc = C.CaseService(tmp_path / "c.sqlite")
    monkeypatch.setattr(C, "service", lambda: svc)
    at = AppTest.from_file(str(PROTO / "views" / "investigation.py"), default_timeout=180)
    at.session_state["inv_focus"] = {"kind": "subgraph", "id": "CH-47ABE039E4"}
    at.session_state["user"] = "u_inv1"
    at.run()
    create = lambda: [b for b in at.button if b.label == "Mở hồ sơ điều tra từ chủ thể này"]  # noqa: E731
    create()[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    (case,) = svc.list_cases("u_mgr")
    full = svc.get_case(case["case_id"])
    assert len(full["alerts"]) == 5 and full["source_ref"] == "CH-47ABE039E4"
    assert at.session_state["inv_focus"] == {"kind": "case", "id": case["case_id"]}
    assert case["case_id"] in at.success[0].value and not create()

    at.session_state["inv_kind"] = "subgraph"          # quay lại đúng mạng con đó
    at.session_state["inv_focus"] = {"kind": "subgraph", "id": "CH-47ABE039E4"}
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert not create() and any(case["case_id"] in b.label for b in at.button)
    assert len(svc.list_cases("u_mgr")) == 1


def test_canh_bao_dang_thuoc_ho_so_khac_khong_gan_lai(tmp_path):
    svc = C.CaseService(tmp_path / "c.sqlite")
    edges = I.subgraph("CH-47ABE039E4")["edges"]
    ids, taken = C.register_edge_alerts(svc, "u_inv1", edges)
    assert len(ids) == 5 and not taken
    first = svc.create_case("u_inv1", "INTERNAL_DETECTION", "Hồ sơ trước", alert_ids=ids[:2])
    again, taken = C.register_edge_alerts(svc, "u_inv1", edges)
    assert again == ids[2:] and set(taken) == set(ids[:2]) and set(taken.values()) == {first}
