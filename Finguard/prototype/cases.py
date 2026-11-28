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
                              score=float(r["score_he_thong"]), level=str(r["level"]), model="GBDT 28 + DRRE R7")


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
                   f"(tổng {core.fmt_num(c.total_amount)}).")
    if ev["critical"]:
        out.append(f"{ev['critical']} giao dịch ở mức 🔴 Chặn ngay, {ev['alerts']} giao dịch bị cảnh báo.")
    return out


def str_draft(svc: CaseService, case: dict, ev: dict) -> str:
    """Dự thảo nội bộ (Markdown). KHÔNG phải mẫu biểu chính thức của NHNN; bản đầy đủ thuộc Phase 7."""
    src = "\n".join(f"- {k}: {v}" for k, v in case["source_detail"].items() if v)
    rel = ev["related"]
    top = rel[rel["level"] != "low"].sort_values("score_he_thong", ascending=False).head(15)
    concl = svc.cfg["conclusions"].get(case["conclusion"] or "", "(chưa kết luận)")
    inv = [d for d in case["decisions"] if d["stage"] == "investigator"]
    rev = [d for d in case["decisions"] if d["stage"] == "reviewer"]
    app = [a for a in case["approvals"] if a["decision"] == "approve"]
    return "\n".join([
        f"# Dự thảo báo cáo giao dịch đáng ngờ (STR) — {case['case_id']}",
        f"*{svc.cfg['sources'][case['source_type']]['label']} · trạng thái: {case['status_label']}*", "",
        "> Dự thảo nội bộ do FinGuard AI tổng hợp — KHÔNG phải mẫu biểu chính thức. Cán bộ PCRT kiểm tra và bổ sung KYC.",
        "", "## 1. Nguồn hồ sơ", f"- Mã tham chiếu: {case['source_ref'] or '—'}", src or "", "",
        "## 2. Đối tượng liên quan", *[f"- Tài khoản {a}" for a in ev["accounts"]], "",
        "## 3. Giao dịch đáng ngờ (điểm cao nhất)", "| Thời điểm | Từ | Đến | Số tiền | Tiền tệ | Mức |", "|---|---|---|---|---|---|",
        *[f"| {r.timestamp:%d/%m/%Y %H:%M} | {r.account_id} | {r.counterparty_id} | {r.amount:,.2f} | {r.currency} | "
          f"{core.LEVELS[r.level][1]} |" for r in top.itertuples()], "",
        "## 4. Dấu hiệu đáng ngờ", *([f"- {t}" for t in red_flags(ev)] or ["- (chưa có)"]), "",
        "## 5. Kết quả điều tra", case["findings"] or "(chưa nhập)", "",
        "## 6. Kết luận & phê duyệt", f"- Kết luận: {concl}",
        f"- Cán bộ điều tra: {user_label(svc, inv[-1]['decided_by']) if inv else '—'}",
        f"- Rà soát: {user_label(svc, rev[-1]['decided_by']) + ' — ' + (rev[-1]['rationale'] or '') if rev else '—'}",
        f"- Phê duyệt: {user_label(svc, app[-1]['approver_id']) + ' — ' + app[-1]['reason'] if app else '(chờ phê duyệt)'}",
    ])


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
                         source_detail={"Nguồn": "Engine FinGuard (GBDT 28 + DRRE R7)", "Cảnh báo": alert})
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
