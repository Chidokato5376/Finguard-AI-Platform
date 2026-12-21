"""Cầu nối ANPI: dữ liệu gửi đi, cách chấm, gói web, và ranh giới với phần chấm điểm."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import bridge, outcomes

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "prototype/bundle/network_forecast"
RATES = {"US Dollar": 1.0, "Yen": 0.01}


def raw(rows):
    d = pd.DataFrame(rows, columns=["account_id", "counterparty_id", "timestamp", "amount", "currency", "label"])
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    for c in ("account_id", "counterparty_id"):
        d[c] = d[c].astype("string")
    return d


def events(rows):
    d = pd.DataFrame(rows, columns=["src", "dst", "t", "amount_usd"])
    d["t"] = pd.to_datetime(d["t"])
    d.insert(0, "txid", [f"t{i}" for i in range(len(d))])
    return d


# ---------------------------------------------------------------- cầu nối
def test_test_split_is_refused():
    for s in ("test", "drift"):
        with pytest.raises(ValueError):
            bridge.load_transactions(Path("khong-ton-tai"), ["train", s])


def test_view_converts_to_usd_drops_self_transfers_and_removes_labels():
    d = raw([("B1_a", "B2_b", "2022-09-01 00:00", 100, "Yen", 1), ("B1_a", "B1_a", "2022-09-01 01:00", 5, "US Dollar", 0),
             ("B3_c", "B4_d", "2022-09-01 02:00", 7, "US Dollar", 0)])
    ev, labels = bridge.build_view(d, {"B1"}, RATES)
    assert list(ev.columns) == bridge.EVENT_COLUMNS and "label" not in ev
    assert ev["amount_usd"].tolist() == [1.0] and labels["label"].tolist() == [1]


def test_missing_rate_is_an_error():
    with pytest.raises(ValueError, match="tỷ giá"):
        bridge.build_view(raw([("B1_a", "B2_b", "2022-09-01", 1, "Bitcoin", 0)]), {"B1"}, RATES)


def test_label_column_cannot_slip_through():
    ev = events([("B1_a", "B2_b", "2022-09-01", 1.0)])
    with pytest.raises(ValueError):
        bridge.check_events(ev.assign(label=0))


def test_period_file_never_contains_later_data(tmp_path):
    ev = events([("B1_a", "B2_b", "2022-09-01 10:00", 1.0), ("B1_a", "B2_c", "2022-09-02 00:00", 2.0),
                 ("B1_a", "B2_d", "2022-09-02 00:01", 3.0)])
    m = bridge.write_period(ev, "2022-09-02T00:00:00Z", 500, tmp_path)
    out = pd.read_csv(tmp_path / "events.csv")
    assert m["transactions"] == len(out) == 2 and out["t"].max() == "2022-09-02T00:00:00Z"


def test_large_accounts_are_counted_only_up_to_the_forecast_time():
    ev = events([("B1_a", f"B2_{i}", f"2022-09-0{1 if i < 2 else 3}", 1.0) for i in range(5)])
    assert bridge.hubs(ev, "2022-09-02", 2) == set()
    assert bridge.hubs(ev, "2022-09-04", 2) == {"B1_a"}


def test_confirmed_cases_need_an_approver_and_respect_time(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("account,confirmed_at,approved_by\nB1_a,2022-09-05T00:00:00Z,TP\nB1_b,2022-09-09T00:00:00Z,TP\n")
    assert bridge.load_confirmed(f, "2022-09-06")["account"].tolist() == ["B1_a"]
    assert bridge.load_confirmed(None, "2022-09-06").empty
    f.write_text("account,confirmed_at,approved_by\nB1_a,2022-09-05T00:00:00Z,\n")
    with pytest.raises(ValueError, match="người duyệt"):
        bridge.load_confirmed(f, "2022-09-06")


def test_banks_are_disjoint_and_chosen_from_past_data_only():
    rng = np.random.default_rng(0)
    d = raw([(f"B{rng.integers(60)}_x{i}", f"B{rng.integers(60)}_y{i}", f"2022-09-0{1 + i % 5}", 1, "Yen", 0) for i in range(600)])
    a = bridge.pick_banks(d, "2022-09-03", 60, 1, 0.2)
    b = bridge.pick_banks(d, "2022-09-03", 60, 2, 0.2, exclude=a)
    assert not a & b
    later = d[d["timestamp"] <= "2022-09-03"]
    assert bridge.pick_banks(later, "2022-09-03", 60, 1, 0.2) == a


# ---------------------------------------------------------------- chấm kết quả
def test_new_counterparties_ignore_known_pairs_and_count_each_once():
    known = events([("B_a", "B_b", "2022-09-01", 1.0)])
    fut = events([("B_a", "B_b", "2022-09-03", 1.0), ("B_a", "B_c", "2022-09-03", 1.0), ("B_a", "B_c", "2022-09-04", 1.0)])
    assert outcomes.new_counterparties(known, fut).to_dict() == {"B_a": 1}


def brute_forwarded(known, fut, as_of):
    past = known[known["t"] > bridge.utc(as_of) - outcomes.PASS_WINDOW]
    allx = pd.concat([past, fut])
    return np.array([any(0 < (r.t - i.t).total_seconds() <= 72 * 3600 and i.amount_usd > 0 and .85 <= r.amount_usd / i.amount_usd <= 1
                         for i in allx[allx["dst"] == r.src].itertuples()) for r in fut.itertuples()], bool)


def test_forwarding_matches_the_definition_row_by_row():
    rng = np.random.default_rng(4)
    t = pd.Timestamp("2022-09-01") + pd.to_timedelta(np.sort(rng.integers(0, 10 * 24 * 60, 400)), unit="min")
    s, d = rng.integers(0, 12, 400), rng.integers(0, 12, 400)
    ev = events([(f"B_{a}", f"B_{b}", x, float(v)) for a, b, x, v in zip(s, d, t, rng.integers(50, 120, 400)) if a != b])
    known, fut = outcomes.window(ev, "2022-09-07", 3, 500)
    got = outcomes.forwarded(known, fut, "2022-09-07")
    assert got.any() and (~got).any() and (got == brute_forwarded(known, fut, "2022-09-07")).all()


def test_cluster_expansion_excludes_members_of_other_clusters():
    known = events([("B_x", "B_a", "2022-09-01 20:00", 100.0)])
    fut = events([("B_a", "B_out", "2022-09-02 01:00", 95.0), ("B_a", "B_m2", "2022-09-02 02:00", 95.0),
                  ("B_a", "B_low", "2022-09-02 03:00", 10.0)])
    assert outcomes.cluster_expansion([["B_a"], ["B_m2"]], known, fut, "2022-09-02") == [{"B_out"}, set()]


def test_average_precision_matches_sklearn_with_ties():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)
    for _ in range(20):
        s, y = rng.integers(0, 6, 80), rng.random(80) < 0.2
        y[0] = True
        assert outcomes.average_precision(s, y) == pytest.approx(average_precision_score(y, s))


def test_gate_requires_beating_every_baseline():
    def m(a, b, c):
        return {"accounts": {"ap": {"anpi": a, "new_7d": b, "new_days": c}},
                "clusters": {"ap": {"anpi": a, "recent_outflow": b, "past_forward": c}}}
    g = outcomes.gate([m(.5, .4, .45)] * 4)["accounts"]
    assert g["passed"] and g["rank_by"] == "anpi"
    g = outcomes.gate([m(.5, .4, .6)] * 4)["accounts"]
    assert not g["passed"] and g["rank_by"] == "new_days"
    g = outcomes.gate([m(.9, .4, .45), m(.9, .4, .45), m(.4, .3, .45), m(.4, .3, .45)])["accounts"]
    assert not g["passed"]                          # trung bình cao hơn nhưng chỉ hơn ở 2/4 kỳ


# ---------------------------------------------------------------- ranh giới và gói web
def test_scoring_code_never_imports_the_forecast():
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "prototype").rglob("*.py")]
    # Chỉ phần hiển thị được đọc phần dự báo; mọi mã chấm điểm, cảnh báo, hồ sơ phía dưới thì không.
    allowed = {"network_forecast.py", "case_workspace.py", "forecast_ui.py"}
    pat = re.compile(r"^\s*(from|import)\s+(src\.forecast|forecast|anpi)\b", re.M)
    assert [str(f) for f in files if f.name not in allowed and f.parent.name != "forecast" and pat.search(f.read_text(encoding="utf-8"))] == []


@pytest.fixture(scope="module")
def fc():
    if not (BUNDLE / "meta.json").exists():
        pytest.skip("chưa dựng gói dự báo")
    sys.path.insert(0, str(ROOT / "prototype"))
    import forecast
    return forecast


def test_bundle_has_no_labels_scores_or_future_outcomes(fc):
    for name in ("accounts", "clusters", "links"):
        cols = set(pd.read_parquet(BUNDLE / f"{name}.parquet").columns)
        assert not cols & {"label", "score", "anpi", "prob", "probability", "laundering_pattern"}
    for p in fc.periods():
        a, c, as_of = fc.accounts(p["as_of"]), fc.clusters(p["as_of"]), bridge.utc(p["as_of"])
        g = pd.read_parquet(BUNDLE / "links.parquet")
        g = g[g["period"] == p["as_of"]]
        assert (g.loc[g["phase"] == "trước", "last"] <= as_of).all() and (g.loc[g["phase"] == "sau", "first"] > as_of).all()
        assert a["rank"].tolist() == list(range(1, len(a) + 1))
        if not p["finished"]:
            assert a["hit"].isna().all() and c["hit"].isna().all() and not (g["phase"] == "sau").any()
            assert fc.outcome_text("accounts", next(a.itertuples())) == "Chờ kết quả"


def test_bundle_numbers_agree_with_the_confirmation_report(fc):
    rep = json.loads((ROOT / "reports/anpi_integration/summary_confirm_as_of.json").read_text(encoding="utf-8"))
    assert fc.meta()["gate"] == rep["gate"]
    for p in fc.periods():
        if p["finished"]:
            m, a = p["metrics"]["accounts"], fc.accounts(p["as_of"])
            by = fc.meta()["gate"]["accounts"]["rank_by"]
            if by == "anpi":
                assert int(a["hit"].sum()) == m["top_k"]["anpi"]
            g = fc.links(p["as_of"], a["account"][0])
            assert g[g["new"] & (g["src"] == a["account"][0])]["dst"].nunique() == a["n_new"][0]


def test_every_listed_item_can_be_drawn(fc):
    for p in fc.periods():
        for r in fc.accounts(p["as_of"]).itertuples():
            g = fc.links(p["as_of"], r.account)
            pos = fc.account_layout(g, r.account)
            assert len(g) and set(g["src"]) | set(g["dst"]) == set(pos) and fc.account_reason(r)
        for r in fc.clusters(p["as_of"]).itertuples():
            assert fc.cluster_reason(r) and len(r.members) == r.size


def test_no_percentages_shown_for_forecasts(fc):
    a = fc.accounts(fc.periods()[0]["as_of"])
    assert all("%" not in fc.account_reason(r) for r in a.itertuples())
