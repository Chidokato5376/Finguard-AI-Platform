"""Investigation Workspace (FA 2.0 Phase 5) — logic, không phụ thuộc Streamlit để kiểm thử được.

Nguồn dữ liệu:
  * khung mẫu 3 giờ + ngữ cảnh ±24 h của web (core.sample, inference.edges) — có đặc trưng & SHAP;
  * gói mạng lưới bundle/network/ (scripts/build_network_bundle.py): mạng con của Rapid Fund
    Dispersion Engine trên TOÀN BỘ val HI-Medium, cùng điểm hệ thống của web.

Phân biệt hai loại đường đi:
  * ĐƯỜNG ĐI QUAN SÁT ĐƯỢC — chuỗi giao dịch có thật, nối qua tài khoản chung và đúng thứ tự thời
    gian (bước sau xảy ra sau bước trước, trong max_hold giờ). Mọi cạnh là giao dịch có trong dữ liệu.
  * DÒNG TIỀN SUY LUẬN — thuật toán ghép mỗi khoản ra với khoản vào gần nhất trước nó (Phase 4).
    Đây là giả định để đọc dòng tiền, KHÔNG phải bằng chứng đồng tiền ra là đồng tiền vào (không có số dư).
"""

from __future__ import annotations

import json
from collections import deque
from functools import lru_cache

import numpy as np
import pandas as pd

import core

NET = core.BUNDLE / "network"
NOTE_KINDS = ["Ghi chú", "Nhận định", "Bằng chứng đính kèm", "Cần xác minh", "Kết quả rà soát"]
REVIEW_OUTCOMES = ["Nghi vấn có cơ sở — đề xuất lập STR", "Cần thu thập thêm thông tin", "Không phát hiện bất thường",
                   "Báo động giả"]
TYPE_LABELS = {"FAN_IN": "Gom tiền (FAN-IN)", "FAN_OUT": "Phân tán (FAN-OUT)", "RELAY": "Trung gian chuyển tiếp",
               "GATHER_SCATTER": "Gom rồi tỏa", "CHAIN": "Chuỗi nhiều tầng"}
ROLE_LABELS = {"source": "Nguồn", "intermediary": "Trung gian", "destination": "Đích", "collector": "Tài khoản gom",
               "disperser": "Tài khoản phân tán"}
LIMITATIONS = [
    "Dữ liệu AMLWorld là dữ liệu MÔ PHỎNG của IBM, không có khách hàng thật.",
    "Không có số dư tài khoản: không khẳng định được tiền ở khoản ra chính là tiền của khoản vào.",
    "Thời điểm chỉ chính xác tới phút: các giao dịch cùng phút không được nối với nhau.",
    "Không có thông tin KYC, nghề nghiệp, thiết bị, IP — cán bộ cần bổ sung từ hệ thống nội bộ.",
    "Mạng lưới được dựng trên tập validation (12/09 14:19 → 15/09 01:24/2022); giao dịch ngoài khoảng này không hiển thị.",
    "Giải thích SHAP chỉ có cho giao dịch trong khung 3 giờ của web và giải thích mô hình GBDT M2s, nguồn điểm duy nhất của hệ thống.",
    "Điểm, mạng con và SHAP là căn cứ hỗ trợ điều tra, KHÔNG phải bằng chứng pháp lý hay kết luận rửa tiền.",
]


# ---------------------------------------------------------------- nạp dữ liệu
def tx_key(account: str, counterparty: str, timestamp, amount: float) -> str:
    """Khóa ổn định của giao dịch — trùng định dạng khóa của src/network/graph.py."""
    return f"{account}|{counterparty}|{pd.Timestamp(timestamp):%Y-%m-%dT%H:%M}|{amount:.2f}"


def available() -> bool:
    return (NET / "subgraphs.parquet").exists()


@lru_cache(maxsize=1)
def network() -> dict:
    subs = pd.read_parquet(NET / "subgraphs.parquet")
    subs["metrics"] = subs["metrics"].map(json.loads)
    subs["roles"] = subs["roles"].map(json.loads)
    edges = pd.read_parquet(NET / "edges.parquet")
    member = pd.read_parquet(NET / "membership.parquet")
    links = pd.read_parquet(NET / "links.parquet")
    meta = json.loads((NET / "meta.json").read_text(encoding="utf-8"))
    rates = json.loads((NET / "fx_rates.json").read_text(encoding="utf-8"))
    types = member.merge(subs[["id", "type"]], left_on="subgraph_id", right_on="id")
    tags = types.groupby("eid")["type"].agg(lambda s: ",".join(sorted(set(s))))
    edges["patterns"] = edges["eid"].map(tags).fillna("")
    return {"subgraphs": subs.set_index("id", drop=False), "edges": edges, "member": member, "links": links,
            "meta": meta, "rates": rates}


@lru_cache(maxsize=1)
def all_edges() -> pd.DataFrame:
    """Hợp nhất giao dịch của web (khung + ngữ cảnh) và của gói mạng lưới, khử trùng theo khóa."""
    import inference as inf

    net = network()
    rates = net["rates"]
    w = inf.edges().copy()
    w["key"] = [tx_key(a, c, t, m) for a, c, t, m in zip(w["account_id"], w["counterparty_id"], w["timestamp"], w["amount"])]
    w["usd"] = (w["amount"] * w["currency"].astype(str).map(rates).fillna(np.nan)).round(2)
    w["source"] = "khung web"
    n = net["edges"].rename(columns={"score_he_thong": "score_he_thong"}).assign(source="gói mạng lưới")
    cols = ["key", "timestamp", "account_id", "counterparty_id", "amount", "currency", "usd", "score_he_thong",
            "level", "label", "laundering_pattern", "source"]
    out = pd.concat([n[cols + ["patterns"]], w[cols].assign(patterns="")], ignore_index=True)
    out = out.drop_duplicates("key", keep="first").sort_values("timestamp", kind="stable").reset_index(drop=True)
    out["account_id"] = out["account_id"].astype(str)
    out["counterparty_id"] = out["counterparty_id"].astype(str)
    return out


# ---------------------------------------------------------------- mạng con
def subgraph(subgraph_id: str) -> dict:
    net = network()
    row = net["subgraphs"].loc[subgraph_id]
    eids = net["member"].loc[net["member"]["subgraph_id"] == subgraph_id, "eid"]
    edges = net["edges"][net["edges"]["eid"].isin(eids)].sort_values("timestamp")
    return {"row": row, "edges": edges, "roles": row["roles"], "metrics": row["metrics"]}


def subgraphs_for(accounts=(), keys=()) -> pd.DataFrame:
    """Mạng con chạm tới các tài khoản hoặc giao dịch đã cho, xếp theo chỉ báo rủi ro mạng lưới."""
    net = network()
    e = net["edges"]
    hit = e["key"].isin(set(keys)) | e["account_id"].isin(set(accounts)) | e["counterparty_id"].isin(set(accounts))
    ids = net["member"].loc[net["member"]["eid"].isin(e.loc[hit, "eid"]), "subgraph_id"].unique()
    return net["subgraphs"].loc[ids].sort_values("nri", ascending=False)


# ---------------------------------------------------------------- dòng thời gian
def timeline(accounts, start=None, end=None, min_level: str = "low") -> pd.DataFrame:
    e = all_edges()
    accounts = set(accounts)
    t = e[e["account_id"].isin(accounts) | e["counterparty_id"].isin(accounts)]
    if start is not None:
        t = t[t["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        t = t[t["timestamp"] <= pd.Timestamp(end)]
    rank = {"low": 0, "medium": 1, "critical": 2}
    t = t[t["level"].map(rank) >= rank[min_level]]
    t = t.copy()
    t["direction"] = np.where(t["account_id"].isin(accounts) & t["counterparty_id"].isin(accounts), "nội bộ nhóm",
                              np.where(t["account_id"].isin(accounts), "chuyển đi", "nhận vào"))
    return t


# ---------------------------------------------------------------- truy vết
@lru_cache(maxsize=1)
def _index() -> dict:
    """Chỉ mục sắp xếp theo người gửi / người nhận — tra cứu bằng tìm nhị phân (thay groupby-dict chậm)."""
    e = all_edges()
    out = {}
    for side in ("account_id", "counterparty_id"):
        values = e[side].to_numpy(dtype=object)
        order = np.argsort(values, kind="stable")
        out[side] = (order, values[order])
    return out


def _rows_of(account: str, side: str) -> pd.DataFrame:
    order, values = _index()[side]
    lo, hi = np.searchsorted(values, account, side="left"), np.searchsorted(values, account, side="right")
    return all_edges().iloc[np.sort(order[lo:hi])]


def prob_text(p: float) -> str:
    """Xác suất ước tính — ở đuôi trên hiệu chỉnh chạm trần nên không ghi 100%."""
    return "≥ 99,5%" if p >= 0.995 else core.fmt_pct(p, 1)


def trace(account: str, direction: str = "forward", depth: int = 3, max_hold_hours: float = 72,
          start=None, max_edges: int = 400) -> pd.DataFrame:
    """ĐƯỜNG ĐI QUAN SÁT ĐƯỢC: BFS theo thời gian từ `account`.

    forward: các khoản ra của account (từ `start`), rồi khoản ra của người nhận xảy ra SAU khoản trước
    và trong max_hold giờ… backward: đối xứng theo khoản vào. Trả về giao dịch kèm `hop` (1 = trực tiếp).
    """
    hold = pd.Timedelta(hours=max_hold_hours)
    side = "account_id" if direction == "forward" else "counterparty_id"
    first = _rows_of(account, side)
    if start is not None:
        first = first[first["timestamp"] >= pd.Timestamp(start)] if direction == "forward" else \
            first[first["timestamp"] <= pd.Timestamp(start)]
    rows, seen = [], set()
    queue = deque((r, 1) for r in first.itertuples(index=False))
    while queue and len(rows) < max_edges:
        r, hop = queue.popleft()
        if r.key in seen:
            continue
        seen.add(r.key)
        rows.append({**r._asdict(), "hop": hop})
        if hop >= depth:
            continue
        if direction == "forward":
            nxt = _rows_of(r.counterparty_id, side)
            nxt = nxt[(nxt["timestamp"] > r.timestamp) & (nxt["timestamp"] <= r.timestamp + hold)]
        else:
            nxt = _rows_of(r.account_id, side)
            nxt = nxt[(nxt["timestamp"] < r.timestamp) & (nxt["timestamp"] >= r.timestamp - hold)]
        queue.extend((x, hop + 1) for x in nxt.itertuples(index=False))
    return pd.DataFrame(rows)


def inferred_links(keys) -> pd.DataFrame:
    """DÒNG TIỀN SUY LUẬN giữa các giao dịch đã cho (ghép khoản ra với khoản vào gần nhất trước nó)."""
    net = network()
    e = net["edges"].set_index("eid")
    eid_of = dict(zip(net["edges"]["key"], net["edges"]["eid"]))
    ids = {eid_of[k] for k in keys if k in eid_of}
    links = net["links"][net["links"]["in_eid"].isin(ids) & net["links"]["out_eid"].isin(ids)]
    return pd.DataFrame({
        "khoản vào": e.loc[links["in_eid"], "key"].to_numpy(), "khoản ra": e.loc[links["out_eid"], "key"].to_numpy(),
        "trung gian": e.loc[links["in_eid"], "counterparty_id"].to_numpy(),
        "giữ tiền (giờ)": links["hold_hours"].round(2).to_numpy(), "USD ra / USD vào": links["amount_ratio"].round(3).to_numpy(),
    })


# ---------------------------------------------------------------- tóm tắt bằng chứng
def _flow(edges: pd.DataFrame, account: str, side: str) -> dict:
    part = edges[edges["counterparty_id" if side == "in" else "account_id"] == account]
    partner = "account_id" if side == "in" else "counterparty_id"
    if part.empty:
        return {"n_tx": 0}
    share = part.groupby(partner)["usd"].sum() / max(part["usd"].sum(), 1e-12)
    return {"n_tx": int(len(part)), "n_partners": int(part[partner].nunique()), "usd": float(part["usd"].sum()),
            "from": str(part["timestamp"].min()), "to": str(part["timestamp"].max()),
            "hhi": float((share ** 2).sum()), "keys": part["key"].tolist()[:20]}


def evidence_summary(accounts, keys=(), focus_tx=None) -> dict:
    """Tóm tắt bằng chứng 8 mục cho một cảnh báo / mạng lưới / nhóm tài khoản.

    Mỗi mục kèm danh sách khóa giao dịch làm căn cứ; không sinh thông tin ngoài dữ liệu.
    """
    accounts = list(dict.fromkeys(accounts))
    subs = subgraphs_for(accounts, keys)
    t = timeline(accounts)
    focal = accounts[0] if accounts else None
    reason = []
    if focus_tx is not None:
        reason.append({"text": f"Giao dịch ở mức {core.LEVELS[focus_tx['level']][1]}: điểm hệ thống "
                               f"{core.dec(100 * float(focus_tx['score_he_thong']), 3)}, xác suất ước tính "
                               f"{prob_text(float(core.probability(np.array([focus_tx['score_he_thong']]))[0]))}.",
                       "keys": [focus_tx["key"]]})
    for s in subs.head(3).itertuples():
        reason.append({"text": f"Thuộc mạng con {s.id} — {TYPE_LABELS[s.type]}, {s.n_accounts} tài khoản, {s.n_tx} giao "
                               f"dịch, chỉ báo rủi ro mạng lưới {core.dec(s.nri, 3)} (chỉ báo, không phải xác suất).",
                       "keys": subgraph(s.id)["edges"]["key"].tolist()[:20]})
    relevant = t.sort_values("score_he_thong", ascending=False).head(15)
    relay = subs[subs["type"].isin(["RELAY", "CHAIN"])]
    rapid = []
    for s in relay.head(3).itertuples():
        m = s.metrics
        if s.type == "RELAY":
            rapid.append({"text": f"{s.id}: {m['n_links']} lần nhận-rồi-chuyển qua {s.hub}; giữ tiền trung vị "
                                  f"{core.dec(m['hold_hours_median'], 1)} giờ (ngắn nhất {core.dec(m['hold_hours_min'], 2)} giờ); "
                                  f"USD ra/vào trung vị {core.dec(m['amount_ratio_median'], 2)}; "
                                  f"{m['n_sources']} nguồn → {m['n_destinations']} đích.", "subgraph": s.id})
        else:
            rapid.append({"text": f"{s.id}: chuỗi {m['layers']} tầng trung gian, {m['n_accounts']} tài khoản, "
                                  f"{m['n_tx']} giao dịch, {core.fmt_num(m['usd_total'])} USD"
                                  + (" (đã cắt do giới hạn số tài khoản)" if m["truncated"] else "") + ".",
                          "subgraph": s.id})
    network_ev = [{"id": s.id, "type": TYPE_LABELS[s.type], "nri": s.nri, "n_accounts": s.n_accounts, "n_tx": s.n_tx,
                   "n_alert_tx": s.n_alert_tx, "from": str(s.start), "to": str(s.end)} for s in subs.head(10).itertuples()]
    explanation = None
    if focus_tx is not None and "tx_id" in focus_tx and focus_tx.get("tx_id") is not None:
        import inference as inf

        if inf.shap_available():
            x = core.sample().iloc[[int(focus_tx["tx_id"])]]
            _, sv = inf.shap_values(x)
            explanation = {"text": inf.key_factors(sv, x, k=5)[0], "keys": [focus_tx["key"]]}
    missing = list(LIMITATIONS)
    if explanation is None:
        missing.insert(0, "Không có giải thích SHAP cho chủ thể này (giao dịch ngoài khung 3 giờ của web).")
    if subs.empty:
        missing.insert(0, "Không có mạng con nào của Rapid Fund Dispersion Engine chạm tới chủ thể này.")
    return {
        "detection_reason": reason,
        "relevant_transactions": relevant,
        "inflow_evidence": _flow(t, focal, "in") if focal else {"n_tx": 0},
        "rapid_transfer_evidence": rapid,
        "outflow_evidence": _flow(t, focal, "out") if focal else {"n_tx": 0},
        "network_evidence": network_ev,
        "model_explanation": explanation,
        "limitations": missing,
    }


def evidence_markdown(ev: dict, title: str) -> str:
    """Bản xuất Markdown của tóm tắt bằng chứng (đính kèm hồ sơ / dự thảo STR)."""
    def flow(name, f):
        if not f.get("n_tx"):
            return f"- {name}: không có giao dịch trong dữ liệu đã nạp."
        return (f"- {name}: {f['n_tx']} giao dịch, {f['n_partners']} đối tác, {core.fmt_num(f['usd'])} USD, "
                f"{f['from']} → {f['to']}, HHI theo đối tác {core.dec(f['hhi'], 2)}.")

    lines = [f"# Tóm tắt bằng chứng — {title}", "",
             "> Căn cứ hỗ trợ điều tra, không phải bằng chứng pháp lý hay kết luận rửa tiền.", "",
             "## 1. Lý do phát hiện", *([f"- {r['text']}" for r in ev["detection_reason"]] or ["- (không có)"]), "",
             "## 2. Giao dịch liên quan (điểm cao nhất)",
             "| Thời điểm | Từ | Đến | Số tiền | USD | Mức | Mạng con |", "|---|---|---|---|---|---|---|",
             *[f"| {r.timestamp:%d/%m %H:%M} | {r.account_id} | {r.counterparty_id} | {r.amount:,.2f} {r.currency} | "
               f"{r.usd:,.2f} | {core.LEVELS[r.level][1]} | {r.patterns or '—'} |" for r in ev["relevant_transactions"].itertuples()],
             "", "## 3. Bằng chứng dòng tiền vào", flow("Tài khoản trọng tâm nhận", ev["inflow_evidence"]), "",
             "## 4. Bằng chứng chuyển tiếp nhanh", *([f"- {r['text']}" for r in ev["rapid_transfer_evidence"]] or ["- (không có)"]), "",
             "## 5. Bằng chứng dòng tiền ra", flow("Tài khoản trọng tâm chuyển", ev["outflow_evidence"]), "",
             "## 6. Bằng chứng mạng lưới",
             *([f"- {n['id']} · {n['type']} · {n['n_accounts']} tài khoản · {n['n_tx']} GD ({n['n_alert_tx']} cảnh báo) · "
                f"chỉ báo {core.dec(n['nri'], 3)}" for n in ev["network_evidence"]] or ["- (không có)"]), "",
             "## 7. Giải thích mô hình (SHAP)", f"- {ev['model_explanation']['text']}" if ev["model_explanation"] else "- (không có)", "",
             "## 8. Giới hạn & thông tin còn thiếu", *[f"- {x}" for x in ev["limitations"]]]
    return "\n".join(lines)
