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


def test_ghi_chu_dieu_tra_dinh_kem_va_xac_minh():
    store = {"seq": 0, "items": {}}
    case = C.new_case(store, "L3", title="t", accounts=["B1_a"])
    item = C.add_note(case, "Cán bộ PCRT 01", "Sao kê 3 tháng", kind="Bằng chứng đính kèm",
                      attachment={"name": "sao_ke.csv", "data": b"a,b\n1,2\n"}, refs=["CH-0000000000"])
    assert item["attachment"]["size"] == 8 and len(item["attachment"]["sha256"]) == 64
    C.add_note(case, "Cán bộ PCRT 01", "Kiểm tra chủ tài khoản B1_a", kind="Cần xác minh")
    assert [n["id"] for n in C.pending_verifications(case)] == [2]
    C.resolve_verification(case, 2, "Cán bộ PCRT 02", "Đã đối chiếu KYC")
    assert C.pending_verifications(case) == []
    C.add_note(case, "Cán bộ PCRT 01", "", kind="Kết quả rà soát", outcome=I.REVIEW_OUTCOMES[0])
    assert case["notes"][-1]["outcome"] == I.REVIEW_OUTCOMES[0]
    with pytest.raises(ValueError):
        C.add_note(case, "Cán bộ PCRT 01", "  ")
    with pytest.raises(ValueError):
        C.resolve_verification(case, 2, "Cán bộ PCRT 02", "lại")
    assert sum(e["action"] in ("Ghi chú điều tra", "Đã xác minh") for e in case["events"]) == 4


# ---------------------------------------------------------------- giao diện (Streamlit AppTest)
@pytest.mark.parametrize("focus", [
    {"kind": "alert"}, {"kind": "subgraph"}, {"kind": "account", "id": "B0129_8008D3A70"}, {"kind": "case"}])
def test_trang_workspace_khong_loi(focus):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROTO / "views" / "investigation.py"), default_timeout=180)
    at.session_state["inv_focus"] = focus
    at.session_state["user"] = "Cán bộ PCRT 01"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.tabs) == 6
