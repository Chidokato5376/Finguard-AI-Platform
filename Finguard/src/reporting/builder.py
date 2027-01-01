"""Dựng nội dung bản nháp STR (11 nhóm thông tin) từ hồ sơ và bằng chứng — KHÔNG suy diễn.

Nguyên tắc: mỗi trường lấy thẳng từ hồ sơ (CaseService.get_case) hoặc từ gói bằng chứng do bên gọi tính trên dữ liệu
đã chấm điểm; trường không có dữ liệu mang cờ `missing=True` và giá trị None — không điền mặc định, không đoán.
Trường KYC (tên, giấy tờ, địa chỉ…) hệ thống không có nên luôn để cán bộ nhập tay (manual_fields trong cấu hình).

Gói bằng chứng `evidence` (mọi khóa đều tùy chọn):
  transactions: [{tx_key, time, from_account, to_account, from_bank, to_bank, amount, currency, score, level, in_case}]       — in_case: giao dịch thuộc hồ sơ; False: liên quan qua tài khoản
  accounts:     [{account_id, bank, n_tx, n_alerts, max_score, found}]
  network:      {edges: [{src, dst, amount, count}], subgraphs: [{id, pattern, accounts, nri}], clusters: [{id, accounts,
                  transactions, total_amount}]}
  indicators:   [{source, text}]                 — source: "model" (SHAP), "network", "rule"
  data_basis:   chuỗi mô tả nguồn dữ liệu
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime


def _f(key, label, value, required=True):
    missing = value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, (list, dict)) and not value)
    return {"key": key, "label": label, "value": None if missing else value, "required": required, "missing": missing}


def _name(users: dict, uid):
    return users.get(uid, uid) if uid else None


def build_content(case: dict, evidence: dict, cfg: dict, case_cfg: dict, users: dict, manual: dict | None = None,
                  meta: dict | None = None) -> dict:
    """users: {user_id: tên}. Trả về dict JSON-hóa được: meta, manual, sections (11 nhóm), completeness."""
    ev = evidence or {}
    manual = {k: (v.strip() if isinstance(v, str) else v) for k, v in (manual or {}).items()}
    txs = sorted(ev.get("transactions") or [], key=lambda t: str(t.get("time")))
    accounts = ev.get("accounts") or []
    net = ev.get("network") or {}
    inds = ev.get("indicators") or []
    titles = cfg["sections"]
    S: dict[str, dict] = {}

    inv = [d for d in case.get("decisions", []) if d["stage"] == "investigator"]
    rev = [d for d in case.get("decisions", []) if d["stage"] == "reviewer"]
    appr = [a for a in case.get("approvals", []) if a["decision"] == "approve"]

    S["case_information"] = {"fields": [
        _f("case_id", "Mã hồ sơ", case["case_id"]),
        _f("title", "Tiêu đề", case.get("title")),
        _f("priority", "Mức ưu tiên", case.get("priority")),
        _f("case_status", "Trạng thái hồ sơ", case_cfg["statuses"][case["status"]][0]),
        _f("received_at", "Ngày tiếp nhận", (case.get("received_at") or "")[:10] or None),
        _f("due_date", "Hạn xử lý", case.get("due_date"), required=False),
        _f("assignee", "Cán bộ điều tra phụ trách", _name(users, case.get("assignee_id"))),
        _f("conclusion", "Kết luận hồ sơ", case_cfg["conclusions"].get(case.get("conclusion") or "")),
    ] + [_f(m["key"], m["label"], manual.get(m["key"]), m["required"]) for m in cfg["manual_fields"]
         if m["key"] in ("subject_name", "subject_id", "subject_address", "relationship")]}

    S["reporting_source"] = {"fields": [
        _f("source_type", "Nguồn tiếp nhận", case_cfg["sources"][case["source_type"]]["label"]),
        _f("source_ref", "Mã tham chiếu / số văn bản", case.get("source_ref"),
           required=case["source_type"] in ("EXTERNAL_REQUEST", "INTERNAL_DETECTION")),
        *[_f(f"source_detail.{k}", k, v, required=False) for k, v in (case.get("source_detail") or {}).items()],
        _f("alerts", "Cảnh báo liên kết", ", ".join(a["alert_id"] for a in case.get("alerts", [])) or _no_alert(case),
           required=case["source_type"] == "INTERNAL_DETECTION"),
    ]}

    cols = ["time", "from_account", "to_account", "amount", "currency", "level", "score", "in_case"]
    S["related_transactions"] = {
        "fields": [_f("n_transactions", "Số giao dịch", len(txs) or None),
                   _f("n_in_case", "Trong đó thuộc hồ sơ", sum(bool(t.get("in_case")) for t in txs), required=False)],
        "columns": cols, "rows": [{c: t.get(c) for c in cols + ["tx_key", "from_bank", "to_bank"]} for t in txs],
        "note": "Giao dịch thuộc hồ sơ và giao dịch bị cảnh báo của các tài khoản trong hồ sơ, trong phạm vi dữ liệu đã "
                "chấm điểm. Mức / điểm là của mô hình, không phải kết luận."}

    S["related_accounts"] = {"fields": [_f("n_accounts", "Số tài khoản", len(case.get("accounts", [])) or None)],
                             "columns": ["account_id", "bank", "n_tx", "n_alerts", "max_score", "found"],
                             "rows": accounts,
                             "note": "found = False: tài khoản có trong hồ sơ nhưng không xuất hiện trong dữ liệu đã chấm điểm."}

    S["transaction_timeline"] = {"fields": [
        _f("first_tx", "Giao dịch đầu", str(txs[0]["time"])[:16].replace("T", " ") if txs else None),
        _f("last_tx", "Giao dịch cuối", str(txs[-1]["time"])[:16].replace("T", " ") if txs else None),
        _f("span", "Khoảng thời gian", _span(txs) if len(txs) > 1 else None, required=False)],
        "events": [{"time": str(t["time"]), "text": f"{t.get('from_account')} → {t.get('to_account')}: "
                    f"{_num(t.get('amount'))} {t.get('currency') or ''}".strip()} for t in txs]}

    flows: dict[str, dict] = defaultdict(lambda: {"in": 0.0, "out": 0.0, "n_in": 0, "n_out": 0})
    pairs: dict[tuple, dict] = defaultdict(lambda: {"amount": 0.0, "count": 0, "currency": set()})
    for t in txs:
        a = float(t.get("amount") or 0)
        flows[t["from_account"]]["out"] += a
        flows[t["from_account"]]["n_out"] += 1
        flows[t["to_account"]]["in"] += a
        flows[t["to_account"]]["n_in"] += 1
        p = pairs[(t["from_account"], t["to_account"])]
        p["amount"] += a
        p["count"] += 1
        p["currency"].add(t.get("currency"))
    case_accs = set(case.get("accounts", []))
    S["fund_flow_analysis"] = {
        "fields": [_f("n_flows", "Số cặp chuyển tiền quan sát được", len(pairs) or None)],
        "columns": ["account_id", "in_case", "total_in", "n_in", "total_out", "n_out"],
        "rows": [{"account_id": k, "in_case": k in case_accs, "total_in": round(v["in"], 2), "n_in": v["n_in"],
                  "total_out": round(v["out"], 2), "n_out": v["n_out"]}
                 for k, v in sorted(flows.items(), key=lambda kv: -(kv[1]["in"] + kv[1]["out"]))],
        "pairs": [{"src": s, "dst": d, "amount": round(v["amount"], 2), "count": v["count"],
                   "currency": ", ".join(sorted(c for c in v["currency"] if c))}
                  for (s, d), v in sorted(pairs.items(), key=lambda kv: -kv[1]["amount"])],
        "note": "Chỉ dòng tiền QUAN SÁT được (giao dịch có trong dữ liệu). Dữ liệu không có số dư nên không khẳng định "
                "tiền vào chính là tiền ra; tổng cộng gộp nhiều tiền tệ chỉ để so sánh tương đối."}

    edges = net.get("edges") or []
    S["network_diagram"] = {"fields": [
        _f("n_nodes", "Số tài khoản trên sơ đồ", len({e["src"] for e in edges} | {e["dst"] for e in edges}) or None, required=False),
        _f("n_edges", "Số cạnh", len(edges) or None, required=False),
        _f("subgraphs", "Mạng con (Phase 4) gắn với hồ sơ",
           ", ".join(f"{g['id']} ({g.get('pattern')})" for g in net.get("subgraphs") or []) or None, required=False),
        _f("clusters", "Cụm cảnh báo liên quan",
           ", ".join(f"{c['id']} ({c.get('accounts')} TK)" for c in net.get("clusters") or []) or None, required=False)],
        "edges": edges, "highlight": sorted(case_accs),
        "note": "Sơ đồ vẽ từ các giao dịch ở mục 3; chỉ báo mạng lưới là chỉ báo hỗ trợ, không phải xác suất."}

    S["suspicious_indicators"] = {
        "fields": [_f("n_indicators", "Số dấu hiệu từ hệ thống", len(inds) or None, required=False),
                   _f("suspicion_reason", next(m["label"] for m in cfg["manual_fields"] if m["key"] == "suspicion_reason"),
                      manual.get("suspicion_reason"))],
        "items": inds,
        "note": "Dấu hiệu từ mô hình (SHAP), mạng lưới và quy tắc là căn cứ hỗ trợ; lý do nghi ngờ do cán bộ ghi."}

    notes = [n for n in case.get("notes", []) if n.get("text")]
    S["investigation_findings"] = {"fields": [
        _f("findings", "Kết quả điều tra (hồ sơ)", case.get("findings")),
        _f("narrative", next(m["label"] for m in cfg["manual_fields"] if m["key"] == "narrative"), manual.get("narrative")),
        _f("actions_taken", next(m["label"] for m in cfg["manual_fields"] if m["key"] == "actions_taken"),
           manual.get("actions_taken"), required=False)],
        "items": [{"time": n["created_at"], "author": _name(users, n["author_id"]), "kind": n["kind"], "text": n["text"],
                   "verified": bool(n.get("verified_by")), "verification": n.get("verification_result")} for n in notes]}

    S["investigator_assessment"] = {"fields": [
        _f("investigator", "Cán bộ kết luận", _name(users, inv[-1]["decided_by"]) if inv else None),
        _f("investigator_decision", "Đề xuất", case_cfg["conclusions"].get(inv[-1]["decision"]) if inv else None),
        _f("investigator_rationale", "Căn cứ", inv[-1]["rationale"] if inv else None),
        _f("reviewer", "Cán bộ rà soát hồ sơ", _name(users, rev[-1]["decided_by"]) if rev else None),
        _f("reviewer_comment", "Nhận xét rà soát", rev[-1]["rationale"] if rev else None, required=False),
        _f("case_approver", "Lãnh đạo phê duyệt hồ sơ", _name(users, appr[-1]["approver_id"]) if appr else None),
        _f("case_approval_reason", "Ý kiến phê duyệt", appr[-1]["reason"] if appr else None, required=False)]}

    att = case.get("evidence", [])
    S["supporting_evidence"] = {"fields": [
        _f("n_attachments", "Tệp đính kèm", len(att) or None, required=False),
        _f("n_verified", "Mục đã xác minh", sum(bool(n.get("verified_by")) for n in case.get("notes", [])) or None,
           required=False)],
        "items": [{"evidence_id": a["evidence_id"], "name": a["name"], "size": a["size"], "sha256": a["sha256"],
                   "added_by": _name(users, a["added_by"]), "added_at": a["added_at"]} for a in att]}

    for k, s in S.items():
        s["title"] = titles[k]
    req = [(k, f) for k, s in S.items() for f in s["fields"] if f["required"]]
    missing = [{"section": k, "key": f["key"], "label": f["label"]} for k, f in req if f["missing"]]
    return {
        "meta": {"case_id": case["case_id"], "generated_at": datetime.now().isoformat(timespec="seconds"),
                 "data_basis": ev.get("data_basis"), "generator": "FinGuard AI 2.0 — bản nháp tổng hợp từ hồ sơ",
                 **(meta or {})},
        "manual": {m["key"]: manual.get(m["key"]) for m in cfg["manual_fields"]},
        "sections": S,
        "completeness": {"required": len(req), "filled": len(req) - len(missing), "missing": missing},
    }


def _no_alert(case: dict) -> str | None:
    """Hồ sơ nội bộ không gắn cảnh báo nào nhưng có căn cứ khác: ghi rõ căn cứ thay vì chặn báo cáo."""
    if case.get("subgraph_ids"):
        return f"Không gắn cảnh báo riêng; căn cứ là mạng con {case['subgraph_ids'][0]}"
    if case.get("parent_case_id"):
        return f"Không gắn cảnh báo riêng; tách từ hồ sơ {case['parent_case_id']}"
    return None


def _num(x) -> str:
    try:
        return f"{float(x):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _span(txs) -> str:
    try:
        a, b = datetime.fromisoformat(str(txs[0]["time"])), datetime.fromisoformat(str(txs[-1]["time"]))
    except ValueError:
        return None
    mins = int((b - a).total_seconds() // 60)
    return f"{mins // 1440} ngày {mins % 1440 // 60} giờ {mins % 60} phút" if mins >= 1440 else f"{mins // 60} giờ {mins % 60} phút"
