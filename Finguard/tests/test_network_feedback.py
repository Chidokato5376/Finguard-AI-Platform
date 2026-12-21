"""Vòng phản hồi: chỉ vụ do người phê duyệt, bỏ hồ sơ minh họa, không ghi vào cơ sở dữ liệu."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.cases.service import CaseService
from src.forecast import bridge, feedback

ROOT = Path(__file__).resolve().parents[1]


def make(svc, accounts, demo=False, conclusion="STR", decision="approve"):
    c = svc.create_case("u_branch", "BRANCH_REFERRAL", "Thử", priority="Cao", accounts=accounts, is_demo=demo)
    svc.act("u_mgr", c, "start_assessment")
    svc.act("u_mgr", c, "assign", assignee="u_inv1", reason="x")
    svc.act("u_inv1", c, "start_investigation")
    svc.act("u_inv1", c, "complete_investigation", conclusion=conclusion, findings="x")
    svc.act("u_inv1", c, "submit_review")
    svc.act("u_rev", c, "review_pass", reason="x")
    if decision:
        svc.act("u_mgr", c, decision, reason="x")


def test_only_human_approved_real_cases_are_returned(tmp_path):
    db = tmp_path / "c.sqlite"
    svc = CaseService(db)
    make(svc, ["B1_yes", "B1_both"])
    make(svc, ["B1_both"])
    make(svc, ["B1_demo"], demo=True)
    make(svc, ["B1_cleared"], conclusion="NO_STR")
    make(svc, ["B1_rejected"], decision="reject")
    make(svc, ["B1_waiting"], decision=None)
    svc.conn.close()
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    d, demo = feedback.approved_accounts(db)
    assert sorted(d["account"]) == ["B1_both", "B1_yes"] and demo == 1 and (d["approved_by"] == "u_mgr").all()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    f = tmp_path / "v.csv"
    d.to_csv(f, index=False)
    assert len(bridge.load_confirmed(f, "2099-01-01")) == 2
    assert bridge.load_confirmed(f, "2022-09-12").empty            # duyệt sau lúc lập dự báo thì không được dùng


def test_missing_database_gives_an_empty_list(tmp_path):
    d, demo = feedback.approved_accounts(tmp_path / "khong-co.sqlite")
    assert d.empty and list(d.columns) == feedback.COLUMNS and demo == 0


def test_track_record_is_idempotent_and_flags_periods_behind(tmp_path):
    s = json.loads((ROOT / "reports/anpi_integration/summary_confirm_as_of.json").read_text(encoding="utf-8"))
    t = feedback.track_record(s)
    assert len(t) == 2 * len(s["periods"]) and not t.loc[t["list"] == "accounts", "anpi_behind"].any()
    f = tmp_path / "t.csv"
    feedback.merge_record(f, t, "confirm")
    once = f.read_bytes()
    feedback.merge_record(f, t, "confirm")
    assert f.read_bytes() == once and len(pd.read_csv(f)) == len(t)
