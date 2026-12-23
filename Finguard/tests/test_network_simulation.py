"""Mô phỏng mạng và kịch bản phong toả: cách chấm, điều kiện đạt, gói web."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import bridge, simulation

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "prototype/bundle/network_forecast"


def events(rows):
    d = pd.DataFrame(rows, columns=["src", "dst", "t", "amount_usd"])
    d["t"] = pd.to_datetime(d["t"])
    d.insert(0, "txid", [f"t{i}" for i in range(len(d))])
    return d


def gini(x):
    x = np.asarray(x, float)
    return np.abs(x[:, None] - x[None]).sum() / (2 * len(x) ** 2 * x.mean())


# ---------------------------------------------------------------- dữ liệu quanh tài khoản
def test_focal_view_keeps_every_payment_the_partners_receive_and_nothing_later():
    d = pd.DataFrame([("B1_a", "B2_p", "2022-09-01", 10, "Yen", 1), ("B3_x", "B2_p", "2022-09-01", 10, "Yen", 0),
                      ("B3_x", "B4_y", "2022-09-01", 10, "Yen", 0), ("B5_z", "B1_a", "2022-09-01", 10, "Yen", 0),
                      ("B1_a", "B6_q", "2022-09-03", 10, "Yen", 0)],
                     columns=["account_id", "counterparty_id", "timestamp", "amount", "currency", "label"])
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    v = bridge.build_focal_view(d, {"B1_a"}, "2022-09-02", {"Yen": 0.01})
    assert set(zip(v["src"], v["dst"])) == {("B1_a", "B2_p"), ("B3_x", "B2_p")} and list(v.columns) == bridge.EVENT_COLUMNS


# ---------------------------------------------------------------- cách chấm
def test_network_stats_match_a_direct_count():
    rng = np.random.default_rng(1)
    t = pd.Timestamp("2022-09-01") + pd.to_timedelta(np.sort(rng.integers(0, 9 * 24 * 60, 500)), unit="min")
    ev = events([(f"B_{a}", f"B_{b}", x, float(v)) for a, b, x, v in
                 zip(rng.integers(0, 25, 500), rng.integers(0, 40, 500), t, rng.integers(1, 90, 500)) if a != b])
    known, fut = ev[ev["t"] <= "2022-09-06"], ev[ev["t"] > "2022-09-06"]
    s = simulation.network_stats(known, fut, "2022-09-06")
    everyone = sorted(set(ev["src"]) | set(ev["dst"]))
    assert s["transfers"] == len(fut) and s["max_out_degree"] == fut.groupby("src").size().max()
    assert s["new_pairs"] == len(set(zip(fut["src"], fut["dst"])) - set(zip(known["src"], known["dst"])))
    assert s["in_degree_gini"] == pytest.approx(gini(fut.groupby("dst").size().reindex(everyone).fillna(0)))


def test_energy_score_prefers_centred_and_tight_forecasts():
    rng, y = np.random.default_rng(0), np.array([100.0, 50.0])
    good, off, wide = (y + rng.normal(0, 2, (200, 2)), y + 30 + rng.normal(0, 2, (200, 2)), y + rng.normal(0, 40, (200, 2)))
    assert simulation.energy(good, y) < min(simulation.energy(off, y), simulation.energy(wide, y))


def test_last_week_uses_the_same_days_only():
    ev = events([("B_a", "B_b", "2022-09-02 12:00", 1.0), ("B_a", "B_b", "2022-09-04 00:00", 1.0),
                 ("B_a", "B_b", "2022-09-05 00:01", 1.0), ("B_a", "B_b", "2022-09-08 12:00", 1.0)])
    b = simulation.count_baselines(ev, "2022-09-09", 3).loc["B_a"]
    assert b["last_week"] == 2 and b["last_3d"] == 1 and b["last_7d"] == pytest.approx(4 * 3 / 7)


def test_freeze_is_scored_on_transfers_to_known_partners_only():
    ev = events([("B_a", "B_b", "2022-09-08", 1.0), ("B_a", "B_b", "2022-09-10", 1.0), ("B_a", "B_new", "2022-09-10", 1.0)])
    acc = pd.DataFrame({"account": ["B_a"], "blocked": [1.0], "blocked_lo": [0.0], "blocked_hi": [2.0],
                        "partners_receive": [1.0], "partners_receive_sd": [0.5], "partners": [1]})
    r = simulation.score_freeze(ev, "2022-09-09", acc, 3, 500)
    assert r["accounts"] == 1 and r["mae"]["anpi"] == 0 and r["covered"] == 1 and r["distinct"] == 1


def row(cover, new, cal, rep, h=3.0):
    st = dict.fromkeys(simulation.STATS, 100.0)
    m = {"covered": {k: i < cover for i, k in enumerate(st)}, "median": {**st, "new_pairs": new}, "energy": cal}
    return {"horizon_days": h, "actual": st, "last_week": st, "models": {"calendar": m, "replay": {**m, "energy": rep}}}


def test_network_gate_needs_all_three_conditions():
    g = simulation.network_gate
    assert g([row(5, 105, 1, 2)] * 4)["passed"]
    assert not g([row(6, 105, 1, 2)] * 4)["checks"]["coverage"]         # chứa đúng 100%: khoảng quá rộng
    assert not g([row(4, 105, 1, 2)] * 4)["checks"]["coverage"]
    assert not g([row(5, 115, 1, 2)] * 4)["checks"]["new_pairs"]
    assert not g([row(5, 105, 1, 2)] * 2 + [row(5, 105, 2.1, 2)] * 2)["checks"]["beats_replay"]
    assert not g([row(5, 80, 1, 2), row(5, 120, 1, 2)])["checks"]["new_pairs"]      # lệch hai phía không được bù nhau


def test_freeze_gate_falls_back_to_the_best_simple_count():
    def r(a, w):
        return {"mae": {"anpi": a, "last_3d": 2.0, "last_7d": 1.0, "last_week": w}, "covered": 0.9, "distinct": 0.4}
    assert simulation.freeze_gate([r(0.1, 0.3)] * 4)["point_by"] == "anpi"
    g = simulation.freeze_gate([r(0.4, 0.2)] * 4)
    assert not g["point_passed"] and g["point_by"] == "last_week" and g["range_passed"]


# ---------------------------------------------------------------- gói web
@pytest.fixture(scope="module")
def fc():
    if not (BUNDLE / "simulation.json").exists():
        pytest.skip("chưa dựng gói kịch bản")
    sys.path.insert(0, str(ROOT / "prototype"))
    import forecast
    return forecast


def test_bundle_matches_the_confirmation_report_and_locked_protocol(fc):
    import hashlib
    rep = json.loads((ROOT / "reports/anpi_integration/simulation_confirm2.json").read_text(encoding="utf-8"))
    proto = (ROOT / "reports/anpi_integration/PROTOCOL_SIMULATION.md").read_bytes().replace(b"\r\n", b"\n")
    assert fc.simulation()["network_gate"] == rep["network_gate"] and fc.simulation()["freeze_gate"] == rep["freeze_gate"]
    assert rep["protocol_sha256"] == hashlib.sha256(proto).hexdigest()


def test_round_two_matches_its_reports_and_keeps_every_slice(fc):
    import hashlib
    from src.forecast import sim_bundle
    r = fc.simulation()["round2"]
    assert r == json.loads(json.dumps(sim_bundle.round_two(ROOT))) and [x["slice"] for x in r["network"]] == ["confirm2", "confirm3", "li"]
    proto = (ROOT / "reports/anpi_integration/PROTOCOL_SIMULATION_2.md").read_bytes().replace(b"\r\n", b"\n")
    for s in ("confirm3", "li"):
        rep = json.loads((ROOT / f"reports/anpi_integration/freeze_noon_{s}.json").read_text(encoding="utf-8"))
        assert rep["protocol_sha256"] == hashlib.sha256(proto).hexdigest()
    assert not fc.simulation()["network_gate"]["passed"] and len(fc.network_repeats()) == 3      # vòng một giữ nguyên


def test_freeze_tables_are_consistent_and_carry_no_scores(fc):
    a, p = fc.freeze_accounts(), pd.read_parquet(BUNDLE / "freeze_partners.parquet")
    assert not (set(a) | set(p)) & {"label", "score", "prob", "probability", "laundering_pattern"}
    assert a["account"].is_unique and (a["lo"] <= a["hi"]).all() and (p["received"] >= p["sent"]).all()
    s = p.groupby("account")["sent"].sum().reindex(a["account"]).fillna(0).to_numpy()
    assert (s == a["blocked_point"]).all() and set(p["account"]) <= set(a["account"])
    assert (a["partners_hit"] <= a["partners"]).all()


def test_every_account_gets_a_verdict_and_a_drawable_table(fc):
    seen = set()
    for r in fc.freeze_accounts().itertuples():
        level, text = fc.freeze_verdict(r)
        seen.add(level)
        assert text and (fc.freeze_partners(r.account)["rest"] >= 0).all()
        assert level != "clear" or r.distinct
    assert {"clear", "unclear"} <= seen and fc.freeze_row("khong-co") is None


def test_network_totals_are_not_shown_while_the_gate_fails(fc):
    """Giao thức: chưa đạt thì web không hiện dự báo số giao dịch / số cặp mới của toàn mạng."""
    if fc.simulation()["network_gate"]["passed"]:
        pytest.skip("đã đạt")
    assert not {"samples", "network", "forecast"} & set(fc.simulation())
    assert (fc.network_check()["Kết luận"] == "❌ Không đạt").any()


# ---------------------------------------------------------------- vòng hai: lập lúc 12:00
def test_range_is_scored_on_accounts_that_just_opened_a_new_pair():
    ev = events([("B_a", "B_b", "2022-09-02 13:00", 1.0), ("B_a", "B_c", "2022-09-09 11:00", 1.0),
                 ("B_x", "B_b", "2022-09-02 13:00", 1.0), ("B_x", "B_b", "2022-09-09 11:00", 1.0),
                 ("B_a", "B_b", "2022-09-10 00:00", 1.0), ("B_a", "B_b", "2022-09-10 01:00", 1.0)])
    acc = pd.DataFrame({"account": ["B_a", "B_x"], "blocked": [1.0, 0.0], "blocked_lo": [0.0, 0.0], "blocked_hi": [1.0, 0.0]})
    r = simulation.score_range(ev, "2022-09-09 12:00", acc, 3, 500)
    assert r["accounts"] == 1 and r["senders"] == 1 and r["covered"] == 0 and r["point_outside"] == 0
    assert r["interval_score"] == pytest.approx(1 + 10 * 1) and r["mae"]["last_week"] == 1
