"""Quy trình nghiệp vụ phòng, chống rửa tiền (PCRT) và hồ sơ vụ việc.

Bốn luồng đầu vào cùng đổ về MỘT hồ sơ vụ việc dùng chung (case management):
  L1  Chi nhánh / PGD phát hiện giao dịch đáng ngờ → Bộ phận PCRT → điều tra → STR → duyệt → NHNN
  L2  Cơ quan nhà nước (NHNN, Bộ Công an, …) yêu cầu rà soát → phân công → rà soát → phản hồi
  L3  Giám sát tự động (mô hình / quy tắc) → engine chấm điểm → cán bộ đánh giá → điều tra → STR
  L4  Rà soát định kỳ khách hàng rủi ro cao (EDD) → đề xuất xếp hạng / biện pháp → duyệt → cập nhật

Mọi bằng chứng trong hồ sơ (giao dịch, điểm, cụm mạng lưới, SHAP) lấy từ dữ liệu và mô hình thật
của gói prototype. Trạng thái hồ sơ chỉ lưu trong phiên làm việc (chưa nối cơ sở dữ liệu), việc
"gửi NHNN / phản hồi cơ quan" là MÔ PHỎNG — chưa kết nối hệ thống báo cáo thật.
Module này không phụ thuộc Streamlit (trừ get_store) để kiểm thử được.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

import core

ROLES = {"branch": "Chi nhánh / PGD", "officer": "Cán bộ PCRT", "lead": "Lãnh đạo PCRT",
         "system": "Hệ thống FinGuard"}
USERS = {"Trưởng phòng PCRT": "lead", "Cán bộ PCRT 01": "officer", "Cán bộ PCRT 02": "officer",
         "GDV Chi nhánh Hà Nội": "branch"}
OFFICERS = [u for u, r in USERS.items() if r == "officer"]
PRIORITIES = ["Khẩn", "Cao", "Trung bình", "Thấp"]


def _s(kind: str, name: str, role: str, ai: str) -> dict:
    return {"kind": kind, "name": name, "role": role, "ai": ai}


FLOWS: dict[str, dict] = {
    "L1": {
        "name": "Báo cáo nội bộ từ Chi nhánh / PGD", "icon": "🏦",
        "trigger": "Giao dịch viên, kiểm soát viên tại quầy phát hiện dấu hiệu đáng ngờ.",
        "sla_days": 3,
        "decisions": ["Lập báo cáo STR", "Không đủ cơ sở — không lập STR"],
        "submit_if": "Lập báo cáo STR",
        "stages": [
            _s("intake", "Chi nhánh / PGD lập báo cáo nội bộ", "branch",
               "Kiểm tra nhanh tài khoản: điểm rủi ro, cảnh báo sẵn có"),
            _s("assign", "Bộ phận PCRT tiếp nhận & phân công", "lead", "Gợi ý mức ưu tiên theo điểm AI"),
            _s("investigate", "Cán bộ PCRT điều tra", "officer", "Giao dịch liên quan, mạng lưới, SHAP"),
            _s("conclude", "Kết luận STR", "officer", "Dự thảo STR điền sẵn bằng chứng"),
            _s("approve", "Lãnh đạo PCRT phê duyệt", "lead", "Tóm tắt rủi ro một trang"),
            _s("submit", "Gửi báo cáo STR lên NHNN", "officer", "Xuất bản dự thảo STR"),
            _s("close", "Lưu trữ hồ sơ", "system", "Nhật ký kiểm toán đầy đủ"),
        ],
    },
    "L2": {
        "name": "Yêu cầu rà soát từ cơ quan nhà nước", "icon": "🏛️",
        "trigger": "Văn bản của NHNN, Bộ Công an, Viện kiểm sát, Tòa án, cơ quan thuế… gửi ngân hàng.",
        "sla_days": None,  # theo hạn ghi trong văn bản
        "decisions": ["Phát hiện giao dịch đáng ngờ — phản hồi kèm STR", "Không phát hiện — phản hồi kết quả"],
        "submit_if": None,  # luôn phải phản hồi cơ quan yêu cầu
        "stages": [
            _s("intake", "Tiếp nhận văn bản yêu cầu", "officer", "Tra cứu ngay các tài khoản được nêu"),
            _s("assign", "Phân công cán bộ PCRT", "lead", "Đề xuất người xử lý theo tải công việc"),
            _s("investigate", "Rà soát, truy xuất & phân tích", "officer", "Lịch sử giao dịch, cụm liên quan"),
            _s("conclude", "Lập kết quả rà soát", "officer", "Bảng tổng hợp & dự thảo văn bản trả lời"),
            _s("approve", "Lãnh đạo PCRT phê duyệt", "lead", "Đối chiếu hạn phản hồi"),
            _s("submit", "Phản hồi cơ quan yêu cầu", "officer", "Xuất kết quả rà soát"),
            _s("close", "Lưu trữ hồ sơ", "system", "Nhật ký kiểm toán đầy đủ"),
        ],
    },
    "L3": {
        "name": "Giám sát tự động (mô hình / quy tắc)", "icon": "🤖",
        "trigger": "Engine FinGuard chấm điểm 100% giao dịch; giao dịch 🔴 / 🟡 sinh cảnh báo.",
        "sla_days": 3,
        "decisions": ["Lập báo cáo STR", "Không đủ cơ sở — không lập STR"],
        "submit_if": "Lập báo cáo STR",
        "stages": [
            _s("intake", "Engine chấm điểm sinh cảnh báo", "system", "GBDT 28 + DRRE R7, ngưỡng 🔴/🟡"),
            _s("assign", "Phân bổ vào hàng đợi", "lead", "QAPE xếp ca trực tối ưu"),
            _s("review", "Cán bộ đánh giá kết quả chấm điểm", "officer", "Yếu tố SHAP, xác suất hiệu chỉnh"),
            _s("investigate", "Điều tra chuyên sâu", "officer", "Mạng lưới, đường đi của tiền"),
            _s("conclude", "Kết luận STR", "officer", "Dự thảo STR điền sẵn bằng chứng"),
            _s("approve", "Lãnh đạo PCRT phê duyệt", "lead", "Tóm tắt rủi ro một trang"),
            _s("submit", "Gửi báo cáo STR lên NHNN", "officer", "Xuất bản dự thảo STR"),
            _s("close", "Lưu trữ & phản hồi nhãn cho mô hình", "system", "Kết luận thành nhãn huấn luyện lại"),
        ],
    },
    "L4": {
        "name": "Rà soát định kỳ khách hàng rủi ro cao", "icon": "🔁",
        "trigger": "Hệ thống lập danh sách tài khoản rủi ro cao theo tiêu chí (số cảnh báo, điểm cao nhất).",
        "sla_days": 10,
        "decisions": ["Nâng mức rủi ro Cao + giám sát đặc biệt", "Giữ mức rủi ro hiện tại",
                      "Chuyển lập báo cáo STR (Luồng 1)"],
        "submit_if": None,
        "stages": [
            _s("intake", "Lập danh sách khách hàng rủi ro cao", "system", "Xếp hạng tài khoản theo điểm AI"),
            _s("assign", "Phân công rà soát", "lead", "Chia đều theo tải"),
            _s("investigate", "Rà soát tăng cường (EDD)", "officer", "Hồ sơ hành vi & mạng lưới tài khoản"),
            _s("conclude", "Đề xuất xếp hạng rủi ro & biện pháp", "officer", "Căn cứ định lượng từ mô hình"),
            _s("approve", "Lãnh đạo PCRT phê duyệt", "lead", "Tóm tắt rủi ro một trang"),
            _s("submit", "Cập nhật hồ sơ rủi ro khách hàng", "officer", "Ghi nhận mức rủi ro mới"),
            _s("close", "Lưu trữ hồ sơ", "system", "Nhật ký kiểm toán đầy đủ"),
        ],
    },
}

SUBMIT_LABEL = {"L1": "Xác nhận đã gửi STR lên NHNN", "L2": "Xác nhận đã phản hồi cơ quan yêu cầu",
                "L3": "Xác nhận đã gửi STR lên NHNN", "L4": "Xác nhận đã cập nhật hồ sơ rủi ro"}


# --------------------------------------------------------------------------
# Kho hồ sơ
# --------------------------------------------------------------------------

def get_store() -> dict:
    import streamlit as st

    if "case_store" not in st.session_state:
        st.session_state["case_store"] = {"seq": 0, "items": {}}
        seed_demo(st.session_state["case_store"])
    return st.session_state["case_store"]


def focus(case_id: str) -> None:
    """Mở một hồ sơ ở trang Hồ sơ vụ việc (đổi khóa bảng để bỏ lựa chọn dòng cũ)."""
    import streamlit as st

    st.session_state["open_case"] = case_id
    st.session_state["case_table_v"] = st.session_state.get("case_table_v", 0) + 1


def business_due(start: date, days: int) -> date:
    return pd.Timestamp(np.busday_offset(np.datetime64(start, "D"), days, roll="forward")).date()


def days_left(case: dict, today: date | None = None) -> int | None:
    if case.get("due") is None:
        return None
    today = today or date.today()
    return int(np.busday_count(np.datetime64(today, "D"), np.datetime64(case["due"], "D")))


def ui_steps(flow: str) -> list[dict]:
    return [{**s, "role_name": ROLES[s["role"]]} for s in FLOWS[flow]["stages"]]


def step_states(case: dict) -> list[str]:
    """Trạng thái từng bước của một hồ sơ để vẽ thanh tiến trình."""
    stages = FLOWS[case["flow"]]["stages"]
    cur = case["stage"]
    visited = {e["stage"] for e in case["events"]}
    out = []
    for i, s in enumerate(stages):
        if i == cur:
            out.append("done" if s["kind"] == "close" else "cur")
        elif i < cur:
            out.append("done" if s["name"] in visited or i == 0 else "skip")
        else:
            out.append("")
    return out


def stage(case: dict) -> dict:
    return FLOWS[case["flow"]]["stages"][case["stage"]]


def is_open(case: dict) -> bool:
    return stage(case)["kind"] != "close"


def log(case: dict, actor: str, action: str, note: str = "") -> None:
    role = ROLES.get(USERS.get(actor, "system"), actor)
    case["events"].append({"time": datetime.now(), "actor": actor, "role": role,
                           "stage": stage(case)["name"], "action": action, "note": note})


def new_case(store: dict, flow: str, *, title: str, accounts: list[str], tx_ids: list[int] | None = None,
             source: dict | None = None, priority: str = "Trung bình", actor: str = "Hệ thống FinGuard",
             due: date | None = None, demo: bool = False) -> dict:
    store["seq"] += 1
    cid = f"HS-{flow}-{store['seq']:04d}"
    created = datetime.now()
    sla = FLOWS[flow]["sla_days"]
    case = {
        "id": cid, "flow": flow, "title": title, "created": created, "accounts": sorted(set(accounts)),
        "tx_ids": sorted({int(t) for t in (tx_ids or [])}), "source": source or {}, "priority": priority,
        "stage": 0, "assignee": None, "decision": None, "concluded_by": None, "approved_by": None,
        "findings": "", "due": due or (business_due(created.date(), sla) if sla else None),
        "events": [], "notes": [], "subgraph_ids": [], "demo": demo, "submitted_ref": None,
    }
    log(case, actor, "Tạo hồ sơ", FLOWS[flow]["stages"][0]["name"])
    case["stage"] = 1
    store["items"][cid] = case
    return case


def can_act(case: dict, user: str) -> tuple[bool, str]:
    st_ = stage(case)
    role = USERS.get(user)
    if st_["kind"] == "close":
        return False, "Hồ sơ đã đóng."
    if role != st_["role"]:
        return False, f"Bước này do **{ROLES[st_['role']]}** thực hiện."
    if role == "officer" and case["assignee"] and case["assignee"] != user:
        return False, f"Hồ sơ đã phân công cho **{case['assignee']}**."
    if st_["kind"] == "approve" and case["concluded_by"] == user:
        return False, "Nguyên tắc 4 mắt: người kết luận không được tự phê duyệt."
    return True, ""


def actions(case: dict) -> list[str]:
    kind = stage(case)["kind"]
    flow = FLOWS[case["flow"]]
    return {
        "assign": ["Phân công"],
        "review": ["Nâng cấp thành hồ sơ điều tra", "Đóng — báo động giả"],
        "investigate": ["Hoàn tất điều tra"],
        "conclude": list(flow["decisions"]),
        "approve": ["Phê duyệt", "Trả lại để bổ sung"],
        "submit": [SUBMIT_LABEL[case["flow"]]],
    }.get(kind, [])


def _index(case: dict, kind: str) -> int:
    return next(i for i, s in enumerate(FLOWS[case["flow"]]["stages"]) if s["kind"] == kind)


def apply(case: dict, action: str, user: str, note: str = "", assignee: str | None = None) -> None:
    ok, why = can_act(case, user)
    if not ok:
        raise PermissionError(why)
    kind = stage(case)["kind"]
    flow = FLOWS[case["flow"]]
    log(case, user, action, note if not assignee else f"→ {assignee}. {note}".strip())
    if kind == "assign":
        case["assignee"] = assignee or OFFICERS[0]
        case["stage"] += 1
    elif kind == "review":
        if action.startswith("Đóng"):
            case["decision"] = "Báo động giả"
            case["stage"] = _index(case, "close")
        else:
            case["stage"] += 1
    elif kind == "investigate":
        case["findings"] = (case["findings"] + "\n" + note).strip() if note else case["findings"]
        case["stage"] += 1
    elif kind == "conclude":
        case["decision"] = action
        case["concluded_by"] = user
        case["stage"] += 1
    elif kind == "approve":
        if action.startswith("Trả lại"):
            case["approved_by"] = None
            case["stage"] = _index(case, "investigate")
        else:
            case["approved_by"] = user
            need = flow["submit_if"] is None or case["decision"] == flow["submit_if"]
            case["stage"] = _index(case, "submit") if need else _index(case, "close")
    elif kind == "submit":
        case["submitted_ref"] = f"MP-{case['id']}-{datetime.now():%Y%m%d%H%M}"
        case["stage"] = _index(case, "close")


def add_note(case: dict, user: str, note: str, kind: str = "Ghi chú", needs_verification: bool = False,
             attachment: dict | None = None, outcome: str | None = None, refs: list[str] | None = None) -> dict:
    """Ghi chú điều tra có cấu trúc (Phase 5): loại, cờ "cần xác minh", tệp đính kèm, kết quả rà soát,
    khóa giao dịch / mã mạng con làm căn cứ. Ghi thêm vào nhật ký; không sửa / xóa ghi chú cũ."""
    import hashlib

    if not note.strip() and attachment is None and outcome is None:
        raise ValueError("Ghi chú trống.")
    item = {"id": len(case.setdefault("notes", [])) + 1, "time": datetime.now(), "author": user, "kind": kind,
            "text": note.strip(), "needs_verification": bool(needs_verification or kind == "Cần xác minh"),
            "verified_by": None, "verified_at": None, "outcome": outcome, "refs": list(refs or [])}
    if attachment is not None:
        data = attachment["data"]
        item["attachment"] = {"name": attachment["name"], "size": len(data),
                              "sha256": hashlib.sha256(data).hexdigest(), "data": data}
    case["notes"].append(item)
    detail = f"[{kind}] {note.strip()}" + (f" · kết quả: {outcome}" if outcome else "") + \
             (f" · đính kèm {item['attachment']['name']} (sha256 {item['attachment']['sha256'][:12]}…)" if attachment else "")
    log(case, user, "Ghi chú điều tra", detail)
    return item


def resolve_verification(case: dict, note_id: int, user: str, result: str) -> None:
    """Đánh dấu một mục 'cần xác minh' đã được xác minh (kèm kết quả)."""
    item = next(n for n in case.get("notes", []) if n["id"] == note_id)
    if not item["needs_verification"] or item["verified_by"]:
        raise ValueError("Mục này không chờ xác minh.")
    item["verified_by"], item["verified_at"], item["verification_result"] = user, datetime.now(), result
    log(case, user, "Đã xác minh", f"Ghi chú #{note_id}: {result}")


def pending_verifications(case: dict) -> list[dict]:
    return [n for n in case.get("notes", []) if n["needs_verification"] and not n["verified_by"]]


def status_text(case: dict) -> str:
    if not is_open(case):
        return f"Đã đóng · {case['decision'] or '—'}"
    return stage(case)["name"]


def case_for_tx(store: dict, tx_id: int) -> dict | None:
    return next((c for c in store["items"].values() if int(tx_id) in c["tx_ids"]), None)


# --------------------------------------------------------------------------
# Bằng chứng từ dữ liệu & mô hình thật
# --------------------------------------------------------------------------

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


def evidence(case: dict) -> dict:
    """Tổng hợp bằng chứng cho hồ sơ: giao dịch liên quan, rủi ro theo tài khoản, cụm mạng lưới,
    giao dịch rủi ro nhất (để giải thích bằng SHAP). Toàn bộ là điểm thật đã chấm."""
    import inference as inf

    df = core.sample()
    e = inf.edges()
    accs = set(case["accounts"])
    tx = df[df["tx_id"].isin(case["tx_ids"])]
    accs |= set(tx["account_id"].astype(str)) | set(tx["counterparty_id"].astype(str))
    rel = e[e["account_id"].isin(accs) | e["counterparty_id"].isin(accs)].sort_values("timestamp")
    acc = inf.account_risk().reindex(sorted(accs))
    clusters = inf.alert_clusters()
    hit = clusters[clusters["members"].map(lambda m: bool(accs & set(m)))] if not clusters.empty else clusters
    cand = df[df["account_id"].astype(str).isin(accs) | df["counterparty_id"].astype(str).isin(accs)
              | df["tx_id"].isin(case["tx_ids"])]
    top = cand.sort_values("score_he_thong", ascending=False).iloc[0] if len(cand) else None
    found = [a for a in sorted(accs) if a in known_accounts()]
    return {
        "accounts": sorted(accs), "found": found, "missing": sorted(set(case["accounts"]) - set(found)),
        "related": rel, "account_table": acc, "clusters": hit, "top": top,
        "alerts": int((rel["level"] != "low").sum()), "critical": int((rel["level"] == "critical").sum()),
        "max_score": float(100 * rel["score_he_thong"].max()) if len(rel) else float("nan"),
        "max_level": (core.level_of(np.array([rel["score_he_thong"].max()]))[0] if len(rel) else None),
    }


def suggested_priority(ev: dict) -> str:
    if ev["critical"] >= 3 or len(ev["clusters"]) and ev["critical"]:
        return "Khẩn"
    if ev["critical"]:
        return "Cao"
    if ev["alerts"]:
        return "Trung bình"
    return "Thấp"


def red_flags(ev: dict) -> list[str]:
    """Dấu hiệu đáng ngờ diễn đạt bằng lời, rút từ SHAP của giao dịch rủi ro nhất và cụm mạng lưới."""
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


def str_draft(case: dict, ev: dict) -> str:
    """Dự thảo báo cáo nội bộ (định dạng Markdown). KHÔNG phải mẫu biểu chính thức của NHNN."""
    f = FLOWS[case["flow"]]
    src = "\n".join(f"- {k}: {v}" for k, v in case["source"].items() if v)
    rel = ev["related"]
    alerts = rel[rel["level"] != "low"].sort_values("score_he_thong", ascending=False).head(15)
    lines = [
        f"# Dự thảo {'kết quả rà soát' if case['flow'] in ('L2', 'L4') else 'báo cáo giao dịch đáng ngờ (STR)'}",
        f"*Hồ sơ {case['id']} · {f['name']} · lập lúc {datetime.now():%H:%M %d/%m/%Y}*",
        "", "> Bản dự thảo nội bộ do FinGuard AI tổng hợp — KHÔNG phải mẫu biểu chính thức. Cán bộ PCRT chịu "
        "trách nhiệm kiểm tra, bổ sung thông tin khách hàng (KYC) trước khi trình duyệt.", "",
        "## 1. Nguồn hồ sơ", src or "- (không có)", "",
        "## 2. Đối tượng liên quan",
        *[f"- Tài khoản {a} (ngân hàng mã {a.split('_')[0]})" for a in ev["accounts"]], "",
        "## 3. Giao dịch đáng ngờ (điểm cao nhất)",
        "| Thời điểm | Từ | Đến | Số tiền | Tiền tệ | Mức | Điểm |", "|---|---|---|---|---|---|---|",
        *[f"| {r.timestamp:%d/%m/%Y %H:%M} | {r.account_id} | {r.counterparty_id} | {r.amount:,.2f} | {r.currency} | "
          f"{core.LEVELS[r.level][1]} | {100 * r.score_he_thong:.3f} |" for r in alerts.itertuples()],
        "", "## 4. Dấu hiệu đáng ngờ", *([f"- {t}" for t in red_flags(ev)] or ["- (chưa có)"]), "",
        "## 5. Kết quả điều tra của cán bộ", case["findings"] or "(chưa nhập)", "",
        "## 6. Kết luận & đề xuất", f"- Kết luận: {case['decision'] or '(chưa kết luận)'}",
        f"- Người lập: {case['concluded_by'] or case['assignee'] or '—'}",
        f"- Người phê duyệt: {case['approved_by'] or '(chờ phê duyệt)'}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Kịch bản minh họa (đánh dấu rõ là MINH HỌA, tài khoản & giao dịch là dữ liệu thật)
# --------------------------------------------------------------------------

def _cluster_alert(cl: pd.Series) -> tuple[list[str], list[int]]:
    df = core.sample()
    members = set(cl["members"])
    a = df[(df["level"] != "low") & df["account_id"].astype(str).isin(members)]
    a = a.sort_values("score_he_thong", ascending=False)
    if len(a):
        r = a.iloc[0]
        return [str(r["account_id"]), str(r["counterparty_id"])], [int(r["tx_id"])]
    return sorted(members)[:2], []


def seed_demo(store: dict) -> None:
    import inference as inf

    clusters = inf.alert_clusters()
    if clusters.empty or len(clusters) < 4:
        return
    now = datetime.now()

    # L3 — cảnh báo của engine, đang điều tra chuyên sâu
    accs, txs = _cluster_alert(clusters.iloc[0])
    c = new_case(store, "L3", title=f"Cảnh báo 🔴 trong cụm {clusters.iloc[0]['cluster']}", accounts=accs,
                 tx_ids=txs, priority="Khẩn", demo=True,
                 source={"Nguồn": "Engine FinGuard (GBDT 28 + DRRE R7)", "Mã giao dịch": ", ".join(
                     f"TX-{t:06d}" for t in txs)})
    apply(c, "Phân công", "Trưởng phòng PCRT", "Ưu tiên theo điểm AI", assignee="Cán bộ PCRT 01")
    apply(c, "Nâng cấp thành hồ sơ điều tra", "Cán bộ PCRT 01", "Điểm rất cao, nằm trong cụm lớn")

    # L1 — chi nhánh vừa báo cáo, chờ Bộ phận PCRT phân công
    accs, txs = _cluster_alert(clusters.iloc[1])
    new_case(store, "L1", title="Khách hàng chuyển tiền liên tục cho nhiều người nhận mới",
             accounts=accs[:1], priority="Cao", actor="GDV Chi nhánh Hà Nội", demo=True,
             source={"Đơn vị báo cáo": "Chi nhánh Hà Nội (minh họa)", "Người lập": "GDV Chi nhánh Hà Nội",
                     "Dấu hiệu tại quầy": "Chuyển tiền nhanh qua nhiều tài khoản; không giải thích được mục đích"})

    # L2 — văn bản yêu cầu của cơ quan chức năng, đang rà soát
    members = clusters.iloc[2]["members"][:3]
    c = new_case(store, "L2", title="Yêu cầu cung cấp thông tin & rà soát 3 tài khoản", accounts=members,
                 priority="Khẩn", actor="Cán bộ PCRT 02", demo=True,
                 due=business_due(now.date(), 5),
                 source={"Cơ quan yêu cầu": "Cơ quan Cảnh sát điều tra (minh họa)",
                         "Số văn bản": "MH-01/2026 (minh họa)", "Loại yêu cầu": "Cung cấp thông tin & rà soát giao dịch"})
    apply(c, "Phân công", "Trưởng phòng PCRT", "", assignee="Cán bộ PCRT 02")

    # L4 — rà soát định kỳ, cán bộ đã đề xuất, chờ lãnh đạo duyệt (nguyên tắc 4 mắt)
    used = set().union(*[set(x["accounts"]) for x in store["items"].values()])
    acc = inf.account_risk()
    pick = next(a for a in acc.index if a not in used)
    c = new_case(store, "L4", title=f"Rà soát định kỳ tài khoản {pick}", accounts=[pick], priority="Cao",
                 demo=True, source={"Tiêu chí": "Nhiều cảnh báo nhất trong kỳ rà soát",
                                    "Số cảnh báo": int(acc.loc[pick, "alerts"])})
    apply(c, "Phân công", "Trưởng phòng PCRT", "", assignee="Cán bộ PCRT 02")
    apply(c, "Hoàn tất điều tra", "Cán bộ PCRT 02",
          "Tài khoản tham gia nhiều giao dịch bị cảnh báo trong kỳ; đề xuất giám sát đặc biệt.")
    apply(c, "Nâng mức rủi ro Cao + giám sát đặc biệt", "Cán bộ PCRT 02", "")
