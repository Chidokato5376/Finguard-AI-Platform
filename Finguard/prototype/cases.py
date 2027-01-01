"""Lớp nối giữa web và quản lý hồ sơ PCRT (FA 2.0 Phase 6).

Mọi thay đổi dữ liệu hồ sơ đi qua `src.cases.CaseService` (SQLite, RBAC ở tầng xử lý, nhật ký chỉ-ghi-thêm).
File này chỉ: mở dịch vụ dùng chung cho mọi phiên, chọn người dùng đang đăng nhập (demo), tạo hồ sơ minh họa
lần đầu, và các hàm tổng hợp bằng chứng từ dữ liệu / mô hình thật để hiển thị.

CSDL: biến môi trường FINGUARD_CASE_DB, mặc định prototype/data/cases.sqlite (không đưa lên git). Trên máy chủ
demo, mọi người xem dùng chung một CSDL; quản trị viên có thể đặt lại dữ liệu minh họa.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import core

sys.path.insert(0, str(core.ROOT))
from src.cases import CaseService, PermissionDenied, WorkflowError  # noqa: E402,F401
from src.reporting import STRService  # noqa: E402

DB_PATH = Path(os.environ.get("FINGUARD_CASE_DB") or (core.HERE / "data" / "cases.sqlite"))
DEFAULT_USER = "u_mgr"
SOURCE_ICON = {"BRANCH_REFERRAL": "🏦", "EXTERNAL_REQUEST": "🏛️", "INTERNAL_DETECTION": "🤖", "MANUAL_REFERRAL": "🗂️"}
LIFECYCLE = ["NEW", "INITIAL_ASSESSMENT", "ASSIGNED", "UNDER_INVESTIGATION", "INVESTIGATION_COMPLETED", "PENDING_REVIEW",
             "PENDING_APPROVAL", "APPROVED", "STR_DRAFTING", "REPORTED", "CLOSED"]
SIDE = {"PENDING_INFO": "UNDER_INVESTIGATION", "RETURNED": "PENDING_REVIEW"}


# ---------------------------------------------------------------- dịch vụ & người dùng
def _make_service() -> CaseService:
    svc = CaseService(DB_PATH)
    if svc.is_empty():
        try:
            seed_demo(svc)
        except Exception:  # noqa: BLE001 — thiếu gói dữ liệu thì vẫn chạy với CSDL trống
            pass
    return svc


def service() -> CaseService:
    import streamlit as st

    @st.cache_resource
    def _cached() -> CaseService:
        return _make_service()

    return _cached()


def str_service() -> STRService:
    """Dịch vụ báo cáo STR dùng chung CSDL / khóa / nhật ký với CaseService (Phase 7)."""
    import streamlit as st

    @st.cache_resource
    def _cached(_svc_id: int) -> STRService:
        return STRService(service())

    return _cached(id(service()))


def reset_demo(user: str) -> None:
    """Quản trị viên đặt lại CSDL minh họa (xóa file, dựng lại). Chỉ dùng cho môi trường demo."""
    import streamlit as st

    svc = service()
    svc._require(user, "reset_demo")
    svc.conn.close()
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(DB_PATH) + suffix)
        if p.exists():
            p.unlink()
    st.cache_resource.clear()
    fresh = service()
    with fresh.conn:
        fresh._audit(user, None, "reset_demo", reason="Đặt lại dữ liệu minh họa")


def current_user() -> str:
    import streamlit as st

    return st.session_state.get("user", DEFAULT_USER)


def user_label(svc: CaseService, user_id: str | None) -> str:
    if not user_id:
        return "—"
    u = next((x for x in svc.users() if x["user_id"] == user_id), None)
    return u["name"] if u else user_id


def focus(case_id: str) -> None:
    import streamlit as st

    st.session_state["open_case"] = case_id
    st.session_state["case_table_v"] = st.session_state.get("case_table_v", 0) + 1


def days_left(case: dict) -> int | None:
    if not case.get("due_date"):
        return None
    return int(np.busday_count(np.datetime64(pd.Timestamp.today().date(), "D"), np.datetime64(case["due_date"][:10], "D")))


# ---------------------------------------------------------------- giao dịch của web
def window_keys() -> dict[str, int]:
    """Khóa giao dịch → tx_id của khung 3 giờ trên web."""
    import investigation as I

    df = core.sample()
    return {I.tx_key(a, c, t, m): int(i) for a, c, t, m, i in
            zip(df["account_id"], df["counterparty_id"], df["timestamp"], df["amount"], df["tx_id"])}


def key_of(tx_id: int) -> str:
    import investigation as I

    r = core.sample().iloc[int(tx_id)]
    return I.tx_key(r["account_id"], r["counterparty_id"], r["timestamp"], r["amount"])


def register_window_alert(svc: CaseService, user: str, tx_id: int) -> str:
    r = core.sample().iloc[int(tx_id)]
    return svc.register_alert(user, key_of(tx_id), account_id=str(r["account_id"]), counterparty_id=str(r["counterparty_id"]),
                              tx_time=r["timestamp"], amount=float(r["amount"]), currency=str(r["currency"]),
                              score=float(r["score_he_thong"]), level=str(r["level"]), model=core.model_name())


def register_edge_alerts(svc: CaseService, user: str, edges: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Ghi nhận cảnh báo cho các giao dịch bị cảnh báo của một mạng con.

    Trả về (mã cảnh báo gắn được, {mã cảnh báo đang thuộc hồ sơ mở khác: mã hồ sơ đó}).
    """
    ids, taken = [], {}
    for e in edges[edges["level"] != "low"].itertuples():
        alert_id = svc.register_alert(user, e.key, account_id=str(e.account_id), counterparty_id=str(e.counterparty_id),
                                      tx_time=e.timestamp, amount=float(e.amount), currency=str(e.currency),
                                      score=float(e.score_he_thong), level=str(e.level), model=core.model_name())
        other = svc.open_case_of_alert(alert_id)
        if other:
            taken[alert_id] = other
        else:
            ids.append(alert_id)
    return ids, taken


def known_accounts() -> set[str]:
    import inference as inf

    e = inf.edges()
    return set(e["account_id"]) | set(e["counterparty_id"])


def parse_accounts(text: str) -> list[str]:
    raw = [t.strip().strip(",;") for t in text.replace(",", "\n").replace(";", "\n").split()]
    return [t for t in raw if t]


def parse_tx(text: str) -> list[int]:
    out = []
    for t in text.replace(",", " ").split():
        t = t.strip().upper().removeprefix("TX-")
        if t.isdigit():
            out.append(int(t))
    return out


# ---------------------------------------------------------------- bằng chứng (dữ liệu & mô hình thật)
def evidence(case: dict) -> dict:
    """Giao dịch liên quan, rủi ro theo tài khoản, cụm mạng lưới, giao dịch rủi ro nhất (để giải thích SHAP)."""
    import inference as inf

    df = core.sample()
    e = inf.edges()
    keys = window_keys()
    tx_ids = [keys[k] for k in case["tx_keys"] if k in keys]
    accs = set(case["accounts"])
    tx = df[df["tx_id"].isin(tx_ids)]
    accs |= set(tx["account_id"].astype(str)) | set(tx["counterparty_id"].astype(str))
    rel = e[e["account_id"].isin(accs) | e["counterparty_id"].isin(accs)].sort_values("timestamp")
    clusters = inf.alert_clusters()
    hit = clusters[clusters["members"].map(lambda m: bool(accs & set(m)))] if not clusters.empty else clusters
    cand = df[df["account_id"].astype(str).isin(accs) | df["counterparty_id"].astype(str).isin(accs) | df["tx_id"].isin(tx_ids)]
    top = cand.sort_values("score_he_thong", ascending=False).iloc[0] if len(cand) else None
    found = [a for a in sorted(accs) if a in known_accounts()]
    return {
        "accounts": sorted(accs), "found": found, "missing": sorted(set(case["accounts"]) - set(found)),
        "related": rel, "account_table": inf.account_risk().reindex(sorted(accs)), "clusters": hit, "top": top,
        "tx_ids": tx_ids, "alerts": int((rel["level"] != "low").sum()), "critical": int((rel["level"] == "critical").sum()),
        "max_score": float(100 * rel["score_he_thong"].max()) if len(rel) else float("nan"),
        "max_level": (core.level_of(np.array([rel["score_he_thong"].max()]))[0] if len(rel) else None),
    }


def suggested_priority(ev: dict) -> str:
    if ev["critical"] >= 3 or len(ev["clusters"]) and ev["critical"]:
        return "Khẩn"
    if ev["critical"]:
        return "Cao"
    return "Trung bình" if ev["alerts"] else "Thấp"


def _cluster_total(c) -> str:
    """Tổng tiền các giao dịch bị cảnh báo của cụm, kèm loại tiền; cụm có nhiều loại tiền thì không cộng lẫn."""
    import inference as inf

    e = inf.edges()
    e = e[(e["level"] != "low") & e["account_id"].isin(c.members) & e["counterparty_id"].isin(c.members)]
    by = e.groupby(e["currency"].astype(str))["amount"].sum().sort_values(ascending=False)
    text = " + ".join(f"{core.fmt_num(v)} {k}" for k, v in by.head(3).items())
    return text + (f" + {len(by) - 3} loại tiền khác" if len(by) > 3 else "")


def red_flags(ev: dict) -> list[str]:
    import inference as inf

    out = []
    top = ev["top"]
    if top is not None and inf.shap_available():
        x = core.sample().iloc[[int(top["tx_id"])]]
        _, sv = inf.shap_values(x)
        out += [f"Mô hình (SHAP): {t}" for t in inf.key_factors(sv, x, k=4)[0].split("; ")]
    for c in ev["clusters"].itertuples() if len(ev["clusters"]) else []:
        out.append(f"Thuộc cụm {c.cluster}: {c.accounts} tài khoản nối bởi {c.transactions} giao dịch bị cảnh báo "
                   f"(tổng {_cluster_total(c)}).")
    if ev["critical"]:
        out.append(f"{ev['critical']} giao dịch ở mức 🔴 Chặn ngay, {ev['alerts']} giao dịch bị cảnh báo.")
    return out


DATA_BASIS = ("AMLWorld HI-Medium (IBM — dữ liệu giao dịch MÔ PHỎNG), khung 3 giờ của tập validation, chấm điểm bằng "
              "GBDT M2s (42 đặc trưng); mạng con từ Rapid Fund Dispersion Engine (Phase 4).")


def str_evidence(case: dict, ev: dict | None = None, max_tx: int = 300) -> dict:
    """Gói bằng chứng cho bản nháp STR (src/reporting/builder.py) — chỉ dữ liệu có thật trong gói đã chấm điểm.
    KHÔNG đưa nhãn rửa tiền / kiểu hình của bộ dữ liệu (label, laundering_pattern) vào báo cáo."""
    import investigation as I

    ev = ev or evidence(case)
    rel = ev["related"].copy()
    keys = set(case["tx_keys"])
    rel["key"] = [I.tx_key(a, c, t, m) for a, c, t, m in zip(rel["account_id"], rel["counterparty_id"], rel["timestamp"], rel["amount"])]
    sel = rel[rel["key"].isin(keys) | (rel["level"] != "low")].sort_values("timestamp").head(max_tx)
    bank = lambda a: str(a).split("_")[0] if "_" in str(a) else None  # noqa: E731
    txs = [{"tx_key": r.key, "time": pd.Timestamp(r.timestamp).isoformat(), "from_account": str(r.account_id),
            "to_account": str(r.counterparty_id), "from_bank": bank(r.account_id), "to_bank": bank(r.counterparty_id),
            "amount": float(r.amount), "currency": str(r.currency), "score": float(r.score_he_thong), "level": str(r.level),
            "in_case": r.key in keys} for r in sel.itertuples()]
    at = ev["account_table"]
    accounts = []
    for a in ev["accounts"]:
        row = at.loc[a] if a in at.index else None
        ok = row is not None and not pd.isna(row.get("sent"))
        accounts.append({"account_id": a, "bank": bank(a), "found": a in ev["found"],
                         "n_tx": int(row["sent"] + row["received"]) if ok else None,
                         "n_alerts": int(row["alerts"]) if ok else None, "max_score": float(row["max_score"]) if ok else None})
    pairs = sel.groupby(["account_id", "counterparty_id"]).agg(amount=("amount", "sum"), count=("amount", "size")).reset_index()
    edges = [{"src": str(r.account_id), "dst": str(r.counterparty_id), "amount": float(r.amount), "count": int(r.count)}
             for r in pairs.itertuples()]
    subs = []
    if I.available():
        sg = I.subgraphs_for(accounts=case["accounts"], keys=case["tx_keys"])
        subs = [{"id": str(r.id), "pattern": str(r.type), "accounts": int(r.n_accounts), "nri": float(r.nri)}
                for r in sg.head(10).itertuples()]
    subs += [{"id": g, "pattern": "gắn thủ công", "accounts": None, "nri": None} for g in case.get("subgraph_ids", [])
             if g not in {x["id"] for x in subs}]
    clusters = [{"id": str(c.cluster), "accounts": int(c.accounts), "transactions": int(c.transactions),
                 "total_amount": float(c.total_amount)} for c in ev["clusters"].itertuples()] if len(ev["clusters"]) else []
    inds = []
    for t in red_flags(ev):
        src = "model" if t.startswith("Mô hình") else "network" if t.startswith("Thuộc cụm") else "rule"
        inds.append({"source": src, "text": t.removeprefix("Mô hình (SHAP): ").replace("🔴 ", "").replace("🟡 ", "")})
    for g in subs[:5]:
        if g.get("nri") is not None:
            inds.append({"source": "network", "text": f"Mạng con {g['id']} kiểu {g['pattern']} ({g['accounts']} tài khoản), "
                                                     f"chỉ báo rủi ro mạng lưới {g['nri']:.2f} (không phải xác suất)."})
    return {"transactions": txs, "accounts": accounts, "network": {"edges": edges, "subgraphs": subs, "clusters": clusters},
            "indicators": inds, "data_basis": DATA_BASIS}


def report_bundle(svc: CaseService, strs: STRService, report_id: str, user: str) -> tuple[dict, dict, dict]:
    """(báo cáo, hồ sơ, tên người dùng) để xuất file."""
    rep = strs.get(report_id, user)
    return rep, svc.get_case(rep["case_id"], user), {u["user_id"]: u["name"] for u in svc.users()}


# ---------------------------------------------------------------- QAPE theo hồ sơ (Phase 7)
def allocation_inputs(svc: CaseService, qcfg: dict):
    """Hồ sơ chưa phân công → CaseTask; cán bộ điều tra → quỹ giờ còn lại sau khi trừ hồ sơ đang xử lý."""
    from src.qape.case_allocation import CaseTask, Investigator, capacity_of, enrich

    rows = svc._q("SELECT * FROM cases ORDER BY received_at, case_id")   # toàn bộ hàng đợi (trang chỉ mở cho lãnh đạo / rà soát)

    def task(c):
        full = svc.get_case(c["case_id"])
        return enrich(CaseTask(case_id=c["case_id"], priority=c["priority"], source_type=c["source_type"],
                               received_at=c["received_at"], n_accounts=max(len(full["accounts"]), 1),
                               n_transactions=len(full["tx_keys"]), n_alerts=len(full["alerts"]),
                               has_network=bool(full["subgraph_ids"]) or bool(full["alerts"]), days_left=days_left(c)), qcfg)

    queue = [task(c) for c in rows if c["status"] in qcfg["allocatable_statuses"]]
    busy = [(c, task(c)) for c in rows if c["status"] in qcfg["busy_statuses"] and c["assignee_id"]]
    cap = capacity_of(qcfg)
    invs = []
    for u in svc.users():
        if u["role"] == "investigator" and u["active"]:
            load = sum(t.hours for c, t in busy if c["assignee_id"] == u["user_id"]) * qcfg["capacity"]["in_progress_factor"]
            invs.append(Investigator(u["user_id"], u["name"], round(max(cap - load, 0), 1)))
    return queue, invs, busy


# ---------------------------------------------------------------- hồ sơ minh họa (đi qua dịch vụ như người dùng thật)
def seed_demo(svc: CaseService) -> None:
    import inference as inf

    clusters = inf.alert_clusters()
    if clusters.empty or len(clusters) < 4:
        return
    df = core.sample()

    def top_alert(members):
        a = df[(df["level"] != "low") & df["account_id"].astype(str).isin(set(members))]
        return int(a.sort_values("score_he_thong", ascending=False).iloc[0]["tx_id"]) if len(a) else None

    # 1 — phát hiện nội bộ: hệ thống tạo, đã phân công, đang điều tra
    tx = top_alert(clusters.iloc[0]["members"])
    alert = register_window_alert(svc, "system", tx)
    r = df.iloc[tx]
    c1 = svc.create_case("system", "INTERNAL_DETECTION", f"Cảnh báo 🔴 TX-{tx:06d} trong cụm {clusters.iloc[0]['cluster']}",
                         priority="Khẩn", accounts=[str(r["account_id"]), str(r["counterparty_id"])], tx_keys=[key_of(tx)],
                         alert_ids=[alert], source_ref=alert, is_demo=True,
                         source_detail={"Nguồn": "Engine FinGuard (GBDT M2s)", "Cảnh báo": alert})
    svc.act("u_mgr", c1, "start_assessment")
    svc.act("u_mgr", c1, "assign", assignee="u_inv1", reason="Ưu tiên theo điểm AI")
    svc.act("u_inv1", c1, "start_investigation")

    # 2 — chi nhánh chuyển thông tin: vừa tiếp nhận
    acc = sorted(clusters.iloc[1]["members"])[0]
    svc.create_case("u_branch", "BRANCH_REFERRAL", "Khách hàng chuyển tiền liên tục cho nhiều người nhận mới",
                    priority="Cao", accounts=[acc], is_demo=True,
                    source_detail={"Đơn vị": "Chi nhánh Hà Nội (minh họa)",
                                   "Dấu hiệu tại quầy": "Chuyển nhanh qua nhiều tài khoản; không giải thích mục đích"})

    # 3 — yêu cầu từ cơ quan nhà nước: đang chờ bổ sung thông tin
    members = sorted(clusters.iloc[2]["members"])[:3]
    c3 = svc.create_case("u_inv2", "EXTERNAL_REQUEST", "Yêu cầu cung cấp thông tin & rà soát 3 tài khoản", priority="Khẩn",
                         accounts=members, source_ref="MH-01/2026 (minh họa)", is_demo=True,
                         due_date=str(np.busday_offset(np.datetime64(pd.Timestamp.today().date(), "D"), 5, roll="forward")),
                         source_detail={"Cơ quan": "Cơ quan Cảnh sát điều tra (minh họa)", "Loại yêu cầu": "Cung cấp thông tin"})
    svc.act("u_rev", c3, "start_assessment")
    svc.act("u_mgr", c3, "assign", assignee="u_inv2", reason="")
    svc.act("u_inv2", c3, "start_investigation")
    svc.act("u_inv2", c3, "request_info", reason="Đề nghị Chi nhánh cung cấp hồ sơ KYC của 3 tài khoản")

    # 4 — khởi tạo nội bộ (rà soát định kỳ): đã điều tra, rà soát, chờ lãnh đạo phê duyệt
    risk = inf.account_risk()
    used = set(members) | {acc, str(r["account_id"]), str(r["counterparty_id"])}
    pick = next(a for a in risk.index if a not in used)
    c4 = svc.create_case("u_inv1", "MANUAL_REFERRAL", f"Rà soát định kỳ tài khoản {pick}", priority="Cao", accounts=[pick],
                         is_demo=True, source_detail={"Tiêu chí": "Nhiều cảnh báo nhất trong kỳ", "Số cảnh báo":
                                                      int(risk.loc[pick, "alerts"])})
    svc.act("u_mgr", c4, "start_assessment")
    svc.act("u_mgr", c4, "assign", assignee="u_inv1", reason="")
    svc.act("u_inv1", c4, "start_investigation")
    svc.add_note("u_inv1", c4, "Tài khoản tham gia nhiều giao dịch bị cảnh báo trong kỳ", kind="Nhận định")
    svc.act("u_inv1", c4, "complete_investigation", conclusion="STR",
            findings="Nhiều giao dịch bị cảnh báo, chuyển tiếp nhanh qua nhiều đích; đề xuất lập STR và giám sát đặc biệt.")
    svc.act("u_inv1", c4, "submit_review")
    svc.act("u_rev", c4, "review_pass", reason="Đủ căn cứ, trình phê duyệt")

    # 5 — (Phase 7) đã được duyệt kết luận STR, đang lập báo cáo: bản nháp tự động còn thiếu trường KYC do cán bộ nhập
    used |= {pick}
    acc5 = [a for a in sorted(clusters.iloc[3]["members"]) if a not in used][:2]
    tx5 = top_alert(clusters.iloc[3]["members"])
    c5 = svc.create_case("u_inv2", "MANUAL_REFERRAL", f"Chuyển tiếp nhanh trong cụm {clusters.iloc[3]['cluster']}", priority="Cao",
                         accounts=acc5, tx_keys=[key_of(tx5)] if tx5 is not None else [], is_demo=True,
                         source_detail={"Tiêu chí": "Cụm cảnh báo có nhiều giao dịch chuyển tiếp"})
    svc.act("u_mgr", c5, "start_assessment")
    svc.act("u_mgr", c5, "assign", assignee="u_inv2", reason="")
    svc.act("u_inv2", c5, "start_investigation")
    svc.add_note("u_inv2", c5, "Tiền vào rồi chuyển đi phần lớn trong thời gian ngắn tới nhiều tài khoản", kind="Nhận định")
    svc.act("u_inv2", c5, "complete_investigation", conclusion="STR",
            findings="Chuỗi chuyển tiếp nhanh qua nhiều tài khoản trong cùng khung giờ; đề xuất lập STR.")
    svc.act("u_inv2", c5, "submit_review")
    svc.act("u_rev", c5, "review_pass", reason="Căn cứ giao dịch đầy đủ")
    svc.act("u_mgr", c5, "approve", reason="Đồng ý lập STR")
    svc.act("u_inv2", c5, "start_str_draft")
    STRService(svc).create_report("u_inv2", c5, str_evidence(svc.get_case(c5)))

    # 6–11 — (Phase 7) hàng đợi chưa phân công cho trang Phân bổ hồ sơ (QAPE): hệ thống tạo từ các cụm cảnh báo thật
    for i in range(4, min(10, len(clusters))):
        tx = top_alert(clusters.iloc[i]["members"])
        if tx is None:
            continue
        alert = register_window_alert(svc, "system", tx)
        if svc.open_case_of_alert(alert):
            continue
        r = df.iloc[tx]
        svc.create_case("system", "INTERNAL_DETECTION", f"Cảnh báo TX-{tx:06d} trong cụm {clusters.iloc[i]['cluster']}",
                        priority=["Khẩn", "Cao", "Trung bình", "Cao", "Thấp", "Trung bình"][i - 4],
                        accounts=[str(r["account_id"]), str(r["counterparty_id"])], tx_keys=[key_of(tx)], alert_ids=[alert],
                        source_ref=alert, is_demo=True,
                        source_detail={"Nguồn": "Engine FinGuard (GBDT M2s)", "Cảnh báo": alert})
