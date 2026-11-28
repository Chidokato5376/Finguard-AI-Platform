"""Bộ phát hiện mẫu Rapid Fund Dispersion trên TemporalGraph và trích mạng con có mã ổn định.

Mẫu (type):
  FAN_IN   — một tài khoản nhận từ ≥ k nguồn khác nhau trong cửa sổ W
  FAN_OUT  — một tài khoản chuyển tới ≥ k đích khác nhau trong cửa sổ W (kèm chỉ báo chia nhỏ)
  RELAY    — tài khoản trung gian: ≥ n lần "nhận rồi chuyển đi trong H giờ" (nguồn → trung gian → đích)
  GATHER_SCATTER — cùng một tài khoản có pha gom (FAN_IN) rồi pha tỏa (FAN_OUT) gần nhau
  CHAIN    — chuỗi nhiều tầng: các bước nhận-rồi-chuyển nối tiếp, mở rộng có giới hạn từ giao dịch hạt giống

Ghép khoản ra với khoản vào: mỗi khoản ra được ghép với khoản vào GẦN NHẤT TRƯỚC NÓ (nhỏ hơn hẳn,
bỏ cùng phút) trong H giờ. Đây là heuristic để nối đường đi GIAO DỊCH; không có số dư nên không
khẳng định đồng tiền ra chính là đồng tiền vào.
"""

from __future__ import annotations

import hashlib
from collections import deque

import numpy as np
import pandas as pd

from src.data.scenarios.stream import DistinctIndex, Query
from src.network.graph import TemporalGraph

HOUR = 3600
PREFIX = {"FAN_IN": "FI", "FAN_OUT": "FO", "RELAY": "RL", "GATHER_SCATTER": "GS", "CHAIN": "CH"}


def stable_id(kind: str, keys) -> str:
    digest = hashlib.sha1("\n".join(sorted(map(str, keys))).encode("utf-8")).hexdigest()[:10].upper()
    return f"{PREFIX[kind]}-{digest}"


# ---------------------------------------------------------------- FAN-IN / FAN-OUT
def _best_windows(entity: np.ndarray, partner: np.ndarray, t: np.ndarray, window: int):
    """Với mỗi thực thể: số đối tác khác nhau lớn nhất trong một cửa sổ (t_end − W, t_end], và t_end."""
    shift = t - t.min() + window + 1
    base = int(shift.max()) + 2 * window + 2
    counts = DistinctIndex(entity, partner, shift, base).count(Query(entity, shift + 1, base), window)
    order = np.lexsort((-counts, entity))
    first = np.r_[True, entity[order][1:] != entity[order][:-1]]
    best = order[first]
    return entity[best], counts[best], t[best]


def fan_patterns(g: TemporalGraph, side: str, cfg: dict) -> list[dict]:
    e = g.edges
    window = int(cfg["window_hours"] * HOUR)
    hub_col, partner_col = ("dst", "src") if side == "in" else ("src", "dst")
    hubs, counts, ends = _best_windows(e[hub_col].to_numpy(), e[partner_col].to_numpy(), e["t"].to_numpy(), window)
    deg = g.degree
    keep = (counts >= cfg["min_partners"]) & (deg[hubs] <= cfg["max_node_degree"])
    t_all, usd_all, partner_all = e["t"].to_numpy(), e["usd"].to_numpy(), e[partner_col].to_numpy()
    out = []
    for hub, end in zip(hubs[keep], ends[keep]):
        ids = g.in_edges(hub) if side == "in" else g.out_edges(hub)
        ids = ids[(t_all[ids] > end - window) & (t_all[ids] <= end)]
        usd = usd_all[ids]
        share = pd.Series(usd).groupby(partner_all[ids]).sum().to_numpy() / max(usd.sum(), 1e-12)
        med = float(np.median(usd))
        metrics = {
            "n_partners": int(len(np.unique(partner_all[ids]))), "n_tx": int(len(ids)), "usd_total": float(usd.sum()),
            "hhi_by_partner": float((share ** 2).sum()), "span_hours": float((t_all[ids].max() - t_all[ids].min()) / HOUR),
            "amount_cv": float(np.std(usd) / max(np.mean(usd), 1e-12)),
        }
        if side == "out":
            tol = cfg.get("similar_amount_tolerance", 0.10)
            metrics["share_similar_amounts"] = float(np.mean(np.abs(usd - med) <= tol * med))
        out.append({"type": "FAN_IN" if side == "in" else "FAN_OUT", "hub": int(hub), "eids": ids,
                    "start": int(t_all[ids].min()), "end": int(t_all[ids].max()), "metrics": metrics})
    return out


# ---------------------------------------------------------------- RELAY (nguồn → trung gian → đích)
def relay_links(g: TemporalGraph, cfg: dict) -> pd.DataFrame:
    """Mỗi khoản ra ghép với khoản vào gần nhất trước nó (nhỏ hơn hẳn) trong max_hold_hours."""
    e = g.edges
    ok = g.degree <= cfg["max_node_degree"]
    ins = e.loc[ok[e["dst"].to_numpy()], ["eid", "dst", "t", "usd", "src"]].rename(
        columns={"eid": "in_eid", "dst": "node", "t": "t_in", "usd": "usd_in", "src": "source"})
    outs = e.loc[ok[e["src"].to_numpy()], ["eid", "src", "t", "usd", "dst"]].rename(
        columns={"eid": "out_eid", "src": "node", "t": "t_out", "usd": "usd_out", "dst": "destination"})
    ins = ins.assign(t=ins["t_in"]).sort_values("t", kind="stable")
    outs = outs.assign(t=outs["t_out"]).sort_values("t", kind="stable")
    links = pd.merge_asof(outs, ins, on="t", by="node", direction="backward", allow_exact_matches=False,
                          tolerance=int(cfg["max_hold_hours"] * HOUR))
    links = links.dropna(subset=["in_eid"]).drop(columns="t")
    links["in_eid"] = links["in_eid"].astype(np.int64)
    links["hold_hours"] = (links["t_out"] - links["t_in"]) / HOUR
    links["amount_ratio"] = links["usd_out"] / links["usd_in"].clip(lower=1e-12)
    links = links[(links["amount_ratio"] >= cfg["min_amount_ratio"]) & (links["amount_ratio"] <= cfg["max_amount_ratio"])]
    return links.reset_index(drop=True)


def relay_patterns(links: pd.DataFrame, cfg: dict, nodes: np.ndarray | None = None) -> list[dict]:
    out = []
    if nodes is not None:
        links = links[np.isin(links["node"].to_numpy(), nodes)]
    grouped = links.groupby("node", sort=False)
    sizes = grouped.size()
    for node in sizes.index[sizes >= cfg["min_links"]]:
        part = grouped.get_group(node)
        ids = np.unique(np.r_[part["in_eid"].to_numpy(), part["out_eid"].to_numpy()])
        triples = part.groupby(["source", "destination"]).size()
        out.append({"type": "RELAY", "hub": int(node), "eids": ids, "start": int(part["t_in"].min()),
                    "end": int(part["t_out"].max()), "metrics": {
                        "n_links": int(len(part)), "n_sources": int(part["source"].nunique()),
                        "n_destinations": int(part["destination"].nunique()),
                        "hold_hours_median": float(part["hold_hours"].median()),
                        "hold_hours_min": float(part["hold_hours"].min()),
                        "amount_ratio_median": float(part["amount_ratio"].median()),
                        "usd_in": float(part.drop_duplicates("in_eid")["usd_in"].sum()),
                        "usd_out": float(part["usd_out"].sum()),
                        "repeated_source_destination_pairs": int((triples >= 2).sum())}})
    return out


# ---------------------------------------------------------------- GATHER-SCATTER
def gather_scatter_patterns(fan_in: list[dict], fan_out: list[dict], cfg: dict) -> list[dict]:
    gap = int(cfg["max_gap_hours"] * HOUR)
    outs = {p["hub"]: p for p in fan_out}
    out = []
    for p in fan_in:
        q = outs.get(p["hub"])
        if q is None or not (q["start"] >= p["start"] and q["start"] <= p["end"] + gap):
            continue
        out.append({"type": "GATHER_SCATTER", "hub": p["hub"], "eids": np.unique(np.r_[p["eids"], q["eids"]]),
                    "start": p["start"], "end": q["end"], "metrics": {
                        "n_sources": p["metrics"]["n_partners"], "n_destinations": q["metrics"]["n_partners"],
                        "usd_in": p["metrics"]["usd_total"], "usd_out": q["metrics"]["usd_total"],
                        "gap_hours": max(0.0, (q["start"] - p["end"]) / HOUR)}})
    return out


# ---------------------------------------------------------------- CHAIN (nhiều tầng)
def chain_patterns(g: TemporalGraph, links: pd.DataFrame, seeds: np.ndarray, cfg: dict) -> list[dict]:
    """Mở rộng hai chiều theo liên kết nhận→chuyển từ mỗi giao dịch hạt giống, giới hạn độ sâu & số node."""
    m = len(g.edges)
    pred = np.full(m, -1, dtype=np.int64)
    pred[links["out_eid"].to_numpy()] = links["in_eid"].to_numpy()
    succ_order = np.argsort(links["in_eid"].to_numpy(), kind="stable")
    succ_src = links["in_eid"].to_numpy()[succ_order]
    succ_dst = links["out_eid"].to_numpy()[succ_order]
    src, dst = g.edges["src"].to_numpy(), g.edges["dst"].to_numpy()
    depth_cap, node_cap = int(cfg["max_depth"]), int(cfg["max_nodes"])
    assigned = np.zeros(m, dtype=bool)
    out = []
    for seed in seeds:
        if assigned[seed]:
            continue
        comp, accounts, truncated = {int(seed)}, {src[seed], dst[seed]}, False
        queue = deque([(int(seed), 0)])
        while queue:
            edge, dist = queue.popleft()
            if dist >= depth_cap:
                continue
            nxt = [pred[edge]] if pred[edge] >= 0 else []
            lo, hi = np.searchsorted(succ_src, edge), np.searchsorted(succ_src, edge, side="right")
            nxt += succ_dst[lo:hi].tolist()
            for n in nxt:
                n = int(n)
                if n in comp:
                    continue
                new = {src[n], dst[n]} - accounts
                if len(accounts) + len(new) > node_cap:
                    truncated = True
                    continue
                comp.add(n)
                accounts |= new
                queue.append((n, dist + 1))
        ids = np.array(sorted(comp), dtype=np.int64)
        assigned[ids] = True
        inside = set(comp)
        local = {}
        for i in sorted(ids, key=lambda x: g.edges["t"].iat[x]):  # quy hoạch động theo thời gian
            p = pred[i]
            local[i] = local[p] + 1 if p in inside and p in local else 0
        layers = max(local.values()) if local else 0
        if layers < cfg["min_layers"]:
            continue
        out.append({"type": "CHAIN", "hub": int(src[seed]), "eids": ids, "start": int(g.edges["t"].iloc[ids].min()),
                    "end": int(g.edges["t"].iloc[ids].max()), "metrics": {
                        "layers": int(layers), "n_accounts": len(accounts), "n_tx": len(ids), "truncated": truncated,
                        "usd_total": float(g.edges["usd"].iloc[ids].sum())}})
    return out


def seed_edges(g: TemporalGraph, cfg: dict) -> np.ndarray:
    if cfg.get("seed", "alerts") == "all":
        return g.edges["eid"].to_numpy()
    s = g.edges["score"].to_numpy()
    valid = np.isfinite(s)
    if not valid.any():
        raise ValueError("seed = alerts nhưng đồ thị không có điểm mô hình.")
    # Ngưỡng tuyệt đối (vd. ngưỡng 🟡 của web) nếu có; nếu không, theo tỷ lệ cảnh báo.
    cut = cfg["seed_min_score"] if cfg.get("seed_min_score") is not None else np.quantile(s[valid], 1 - cfg["seed_top_share"])
    seeds = np.flatnonzero(valid & (s >= cut))
    return seeds[np.argsort(-s[seeds], kind="stable")]  # điểm cao trước


# ---------------------------------------------------------------- mạng con
def roles(g: TemporalGraph, pattern: dict) -> dict[int, str]:
    e = g.edges.iloc[pattern["eids"]]
    senders, receivers = set(e["src"]), set(e["dst"])
    kind, hub = pattern["type"], pattern["hub"]
    out = {}
    for node in senders | receivers:
        if kind in ("FAN_IN", "FAN_OUT", "RELAY", "GATHER_SCATTER") and node == hub:
            out[node] = {"FAN_IN": "collector", "FAN_OUT": "disperser"}.get(kind, "intermediary")
        elif node in senders and node in receivers:
            out[node] = "intermediary"
        elif node in senders:
            out[node] = "source"
        else:
            out[node] = "destination"
    return out


def to_subgraph(g: TemporalGraph, pattern: dict) -> dict:
    e = g.edges.iloc[pattern["eids"]]
    r = roles(g, pattern)
    return {"id": stable_id(pattern["type"], e["key"]), "type": pattern["type"], "hub": g.name(pattern["hub"]),
            "start": pattern["start"], "end": pattern["end"], "eids": pattern["eids"],
            "n_accounts": len(r), "n_tx": len(e), "usd_total": float(e["usd"].sum()),
            "roles": {g.name(k): v for k, v in r.items()}, "metrics": pattern["metrics"]}


def run(g: TemporalGraph, cfg: dict, timings: dict | None = None) -> list[dict]:
    """Chạy mọi bộ phát hiện; khi anchor.require_alert_edge, chỉ giữ mẫu cấu trúc chứa ≥ 1 giao dịch cảnh báo."""
    import time

    timings = {} if timings is None else timings
    anchored = cfg.get("anchor", {}).get("require_alert_edge", False) and np.isfinite(g.edges["score"]).any()
    seeds = seed_edges(g, cfg["chain"]) if np.isfinite(g.edges["score"]).any() else np.array([], dtype=np.int64)
    alert = np.zeros(len(g.edges), dtype=bool)
    alert[seeds] = True

    def keep(patterns: list[dict]) -> list[dict]:
        return [p for p in patterns if alert[p["eids"]].any()] if anchored else patterns

    started = time.perf_counter()
    fi = fan_patterns(g, "in", cfg["fan_in"])
    timings["fan_in"] = time.perf_counter() - started
    started = time.perf_counter()
    fo = fan_patterns(g, "out", cfg["fan_out"])
    timings["fan_out"] = time.perf_counter() - started
    started = time.perf_counter()
    links = relay_links(g, cfg["relay"])
    touched = np.unique(np.r_[g.edges["src"].to_numpy()[seeds], g.edges["dst"].to_numpy()[seeds]]) if anchored else None
    rl = keep(relay_patterns(links, cfg["relay"], touched))
    timings["relay"] = time.perf_counter() - started
    started = time.perf_counter()
    gs = keep(gather_scatter_patterns(fi, fo, cfg["gather_scatter"]))
    timings["gather_scatter"] = time.perf_counter() - started
    started = time.perf_counter()
    ch = chain_patterns(g, links, seeds, cfg["chain"]) if len(seeds) and cfg["chain"].get("enabled", True) else []
    timings["chain"] = time.perf_counter() - started
    started = time.perf_counter()
    subgraphs = [to_subgraph(g, p) for p in keep(fi) + keep(fo) + rl + gs + ch]
    timings["extract"] = time.perf_counter() - started
    timings["n_links"] = len(links)
    timings["n_alert_edges"] = int(alert.sum())
    timings["anchored"] = bool(anchored)
    return subgraphs
