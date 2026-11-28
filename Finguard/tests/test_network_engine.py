"""FA 2.0 Phase 4 — Rapid Fund Dispersion Engine trên các mạng lưới mô phỏng có đáp án biết trước.

Mọi mạng ở đây là DỮ LIỆU MÔ PHỎNG cho kiểm thử, không phải dữ liệu AMLWorld.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.network import detect
from src.network.graph import TemporalGraph, load_config
from src.network.scoring import fit_calibrator, noisy_or

H = 60  # phút


def _graph(rows, scores=None) -> TemporalGraph:
    """rows = (gửi, nhận, phút từ mốc, số tiền)."""
    frame = pd.DataFrame(rows, columns=["account_id", "counterparty_id", "minute", "amount"])
    frame["timestamp"] = pd.Timestamp("2022-09-01") + pd.to_timedelta(frame.pop("minute"), unit="m")
    frame["channel"] = "ach"
    return TemporalGraph.from_frame(frame, usd=frame["amount"].to_numpy(), score=scores)


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def test_do_thi_bo_tu_vong_va_sap_theo_thoi_gian():
    g = _graph([("a", "b", 30, 1.0), ("c", "b", 10, 1.0), ("a", "a", 5, 1.0)])
    assert len(g.edges) == 2
    b = int(np.flatnonzero(g.nodes == "b")[0])
    assert list(g.edges["t"].iloc[g.in_edges(b)]) == sorted(g.edges["t"].iloc[g.in_edges(b)])
    assert g.edges["key"].iloc[0].startswith("a|b|2022-09-01T00:30")


def test_fan_in_phat_hien_dung_tai_khoan_gom(cfg):
    rows = [(f"s{i}", "hub", 10 * i, 1000.0) for i in range(6)]          # 6 nguồn trong 1 giờ
    rows += [("x", "quiet", 0, 5.0), ("y", "quiet", 5, 5.0), ("z", "quiet", 9, 5.0)]  # chỉ 3 nguồn
    found = detect.fan_patterns(_graph(rows), "in", cfg["fan_in"])
    assert [p["hub"] for p in found] == [int(np.flatnonzero(_graph(rows).nodes == "hub")[0])]
    m = found[0]["metrics"]
    assert m["n_partners"] == 6 and m["n_tx"] == 6
    assert m["hhi_by_partner"] == pytest.approx(1 / 6)


def test_fan_in_ngoai_cua_so_khong_tinh(cfg):
    rows = [(f"s{i}", "hub", i * 24 * 60, 1000.0) for i in range(6)]      # mỗi ngày một nguồn
    assert detect.fan_patterns(_graph(rows), "in", cfg["fan_in"]) == []     # cửa sổ 72 h chỉ thấy ≤ 4


def test_fan_in_bo_tai_khoan_qua_lon(cfg):
    rows = [(f"s{i}", "hub", i, 10.0) for i in range(6)]
    cfg["fan_in"]["max_node_degree"] = 5
    assert detect.fan_patterns(_graph(rows), "in", cfg["fan_in"]) == []


def test_fan_out_va_chi_bao_chia_nho(cfg):
    rows = [("hub", f"d{i}", 5 * i, 2000.0) for i in range(6)]
    p = detect.fan_patterns(_graph(rows), "out", cfg["fan_out"])[0]
    assert p["type"] == "FAN_OUT" and p["metrics"]["n_partners"] == 6
    assert p["metrics"]["share_similar_amounts"] == 1.0 and p["metrics"]["amount_cv"] == 0.0


def test_relay_ghep_dung_khoan_vao_truoc(cfg):
    g = _graph([
        ("s1", "m", 0, 1000.0), ("m", "d1", 1 * H, 950.0),      # giữ 1 giờ
        ("s2", "m", 5 * H, 500.0), ("m", "d2", 7 * H, 480.0),   # giữ 2 giờ
        ("s3", "m", 10 * H, 100.0), ("m", "d3", 10 * H, 90.0),  # cùng phút: KHÔNG ghép
        ("m", "d4", 200 * H, 70.0),                             # quá 72 h kể từ khoản vào cuối: KHÔNG ghép
    ])
    links = detect.relay_links(g, cfg["relay"])
    assert sorted(links["hold_hours"].round(3)) == [1.0, 2.0, 5.0]   # d3 ghép với khoản vào s2 (phút 300)
    p = detect.relay_patterns(links, cfg["relay"])[0]
    assert p["type"] == "RELAY" and p["metrics"]["n_links"] == 3
    assert p["metrics"]["hold_hours_min"] == pytest.approx(1.0)


def test_khoan_ra_truoc_khoan_vao_khong_ghep(cfg):
    g = _graph([("m", "d", 0, 100.0), ("s", "m", 30, 100.0)])
    assert detect.relay_links(g, cfg["relay"]).empty


def test_gom_roi_toa(cfg):
    rows = [(f"s{i}", "hub", i * 10, 1000.0) for i in range(5)]
    rows += [("hub", f"d{i}", 120 + i * 10, 900.0) for i in range(5)]
    g = _graph(rows)
    fi, fo = detect.fan_patterns(g, "in", cfg["fan_in"]), detect.fan_patterns(g, "out", cfg["fan_out"])
    gs = detect.gather_scatter_patterns(fi, fo, cfg["gather_scatter"])
    assert len(gs) == 1 and gs[0]["metrics"]["n_sources"] == 5 and gs[0]["metrics"]["n_destinations"] == 5
    sub = detect.to_subgraph(g, gs[0])
    assert sub["roles"]["hub"] == "intermediary" and sub["roles"]["s0"] == "source" and sub["roles"]["d0"] == "destination"


def _chain(n_hops: int, gap: int = 30):
    accounts = [f"a{k}" for k in range(n_hops + 1)]
    rows = [(accounts[k], accounts[k + 1], gap * k, 1000.0 - k) for k in range(n_hops)]
    scores = np.zeros(n_hops)
    scores[-1] = 1.0  # giao dịch cuối là hạt giống
    return _graph(rows, scores=scores)


def test_chuoi_nhieu_tang(cfg):
    g = _chain(4)  # a0 → a1 → a2 → a3 → a4: 3 tài khoản trung gian
    cfg["chain"]["seed_top_share"] = 0.25
    links = detect.relay_links(g, cfg["relay"])
    found = detect.chain_patterns(g, links, detect.seed_edges(g, cfg["chain"]), cfg["chain"])
    assert len(found) == 1 and found[0]["metrics"]["layers"] == 3
    sub = detect.to_subgraph(g, found[0])
    assert sub["roles"] == {"a0": "source", "a1": "intermediary", "a2": "intermediary", "a3": "intermediary",
                            "a4": "destination"}


def test_chuoi_ngan_bi_loai_va_gioi_han_node(cfg):
    cfg["chain"]["seed_top_share"] = 0.5
    g = _chain(2)  # chỉ 1 trung gian < min_layers = 2
    links = detect.relay_links(g, cfg["relay"])
    assert detect.chain_patterns(g, links, detect.seed_edges(g, cfg["chain"]), cfg["chain"]) == []
    g = _chain(8)
    cfg["chain"]["max_nodes"] = 4
    cfg["chain"]["seed_top_share"] = 0.125
    links = detect.relay_links(g, cfg["relay"])
    found = detect.chain_patterns(g, links, detect.seed_edges(g, cfg["chain"]), cfg["chain"])
    assert found[0]["metrics"]["truncated"] and found[0]["metrics"]["n_accounts"] <= 4


def test_ma_mang_con_on_dinh(cfg):
    rows = [(f"s{i}", "hub", 10 * i, 1000.0) for i in range(6)] + [("x", "y", 3, 1.0)]
    a = detect.to_subgraph(_graph(rows), detect.fan_patterns(_graph(rows), "in", cfg["fan_in"])[0])
    shuffled = rows[::-1]
    b = detect.to_subgraph(_graph(shuffled), detect.fan_patterns(_graph(shuffled), "in", cfg["fan_in"])[0])
    assert a["id"] == b["id"] and a["id"].startswith("FI-")
    rows2 = rows + [("s9", "hub", 55, 1000.0)]
    c = detect.to_subgraph(_graph(rows2), detect.fan_patterns(_graph(rows2), "in", cfg["fan_in"])[0])
    assert c["id"] != a["id"]


def test_run_tra_ve_moi_loai_mau(cfg):
    rows = [(f"s{i}", "hub", i * 10, 1000.0) for i in range(5)] + [("hub", f"d{i}", 120 + i * 10, 900.0) for i in range(5)]
    rows += [("c0", "c1", 0, 500.0), ("c1", "c2", 30, 490.0), ("c2", "c3", 60, 480.0), ("c3", "c4", 90, 470.0)]
    scores = np.zeros(len(rows))
    scores[-1] = 1.0
    cfg["chain"]["seed_top_share"] = 0.05
    cfg["anchor"]["require_alert_edge"] = False
    timings = {}
    subs = detect.run(_graph(rows, scores), cfg, timings)
    assert {s["type"] for s in subs} == {"FAN_IN", "FAN_OUT", "RELAY", "GATHER_SCATTER", "CHAIN"}
    assert len({s["id"] for s in subs}) == len(subs)
    assert {"fan_in", "fan_out", "relay", "chain", "extract"} <= set(timings)


def test_neo_vao_canh_bao_chi_giu_mau_co_giao_dich_canh_bao(cfg):
    rows = [(f"s{i}", "hubA", i * 10, 1000.0) for i in range(6)]   # FAN_IN có cảnh báo
    rows += [(f"t{i}", "hubB", i * 10, 1000.0) for i in range(6)]  # FAN_IN không có cảnh báo
    scores = np.zeros(len(rows))
    scores[2] = 1.0
    cfg["chain"]["seed_top_share"] = 1 / len(rows)
    subs = detect.run(_graph(rows, scores), cfg)
    fan_in = [s for s in subs if s["type"] == "FAN_IN"]
    assert [s["hub"] for s in fan_in] == ["hubA"]
    cfg["anchor"]["require_alert_edge"] = False
    assert {s["hub"] for s in detect.run(_graph(rows, scores), cfg) if s["type"] == "FAN_IN"} == {"hubA", "hubB"}


def test_chi_bao_noisy_or_va_hieu_chinh():
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert noisy_or([0.9, 0.1, 0.1, 0.1, 0.1, 0.99], k=1) == pytest.approx(0.99)
    assert noisy_or([]) == 0.0
    cal = fit_calibrator(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    p = cal.predict(np.array([0.0, 0.5, 1.0]))
    assert np.all(np.diff(p) >= 0) and 0 <= p.min() and p.max() <= 1
