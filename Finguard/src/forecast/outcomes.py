"""Chấm dự báo: điều gì đã xảy ra sau kỳ dự báo, và ANPI có hơn cách xếp hạng đơn giản không.

Định nghĩa viết lại độc lập với mã ANPI (có test so khớp), để việc chấm không phụ thuộc vào chính hệ được chấm.
  * Tài khoản mở rộng đối tác: trong kỳ, gửi tiền cho ≥ 2 tài khoản chưa từng gửi trước đó.
  * Cụm chuyển tiền ra ngoài: một thành viên chuyển tiếp tiền cho tài khoản ngoài cụm. "Chuyển tiếp" = trong 72 giờ
    trước đó vừa nhận một khoản, và khoản gửi đi bằng 85–100% khoản nhận. ANPI gọi đây là "mở rộng", nhưng trên lát phát
    triển 56/57 lần là chuyển cho đối tác đã quen, nên FinGuard không dùng chữ đó.
Cả hai là thay đổi của mạng lưới, KHÔNG phải nhãn rửa tiền.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecast.bridge import hubs, utc

PASS_WINDOW = pd.Timedelta(hours=72)
PASS_RATIO = (0.85, 1.0)
RECENT = pd.Timedelta(days=7)


def window(ev: pd.DataFrame, as_of, horizon_days: float, limit: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(đã biết, xảy ra trong kỳ), cùng bỏ các tài khoản đã tách riêng lúc lập."""
    t = utc(as_of)
    h = hubs(ev, t, limit)
    e = ev[~ev["src"].isin(h) & ~ev["dst"].isin(h)]
    return e[e["t"] <= t], e[(e["t"] > t) & (e["t"] <= t + pd.Timedelta(days=horizon_days))]


def new_counterparties(known: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
    """Số người nhận mới của từng tài khoản gửi trong kỳ."""
    old = pd.MultiIndex.from_frame(known[["src", "dst"]].drop_duplicates())
    pairs = future[["src", "dst"]].drop_duplicates()
    return pairs[~pd.MultiIndex.from_frame(pairs).isin(old)].groupby("src").size()


def recent_new_counterparties(known: pd.DataFrame, as_of) -> pd.Series:
    """Mốc đơn giản của danh sách tài khoản: số người nhận mới trong 7 ngày qua."""
    first = known.groupby(["src", "dst"], sort=False)["t"].min().reset_index()
    return first[first["t"] > utc(as_of) - RECENT].groupby("src").size()


def recent_outflow(known: pd.DataFrame, as_of) -> pd.Series:
    """Mốc đơn giản của danh sách cụm: số giao dịch gửi đi trong 7 ngày qua."""
    return known[known["t"] > utc(as_of) - RECENT].groupby("src").size()


def forwarded(known: pd.DataFrame, future: pd.DataFrame, as_of) -> np.ndarray:
    """Cờ "chuyển tiếp" cho từng giao dịch trong kỳ."""
    past = known[known["t"] > utc(as_of) - PASS_WINDOW]
    allx = pd.concat([past, future])
    inflow = {a: (g["t"].to_numpy(), g["amount_usd"].to_numpy()) for a, g in
              allx[allx["dst"].isin(set(future["src"]))].sort_values("t", kind="stable").groupby("dst")}
    flag = np.zeros(len(future), bool)
    for i, (s, t, a) in enumerate(zip(future["src"], future["t"].to_numpy(), future["amount_usd"])):
        if s not in inflow:
            continue
        ti, ai = inflow[s]
        lo, hi = np.searchsorted(ti, t - PASS_WINDOW.to_timedelta64(), "left"), np.searchsorted(ti, t, "left")
        x = ai[lo:hi]
        x = x[x > 0]
        flag[i] = bool(((a / x >= PASS_RATIO[0]) & (a / x <= PASS_RATIO[1])).any())
    return flag


def cluster_expansion(clusters: list[list[str]], known: pd.DataFrame, future: pd.DataFrame, as_of) -> list[set[str]]:
    """Với mỗi cụm: tập tài khoản ngoài mọi cụm mà thành viên đã chuyển tiếp tiền tới."""
    owner = {a: i for i, c in enumerate(clusters) for a in c}
    f = future[forwarded(known, future, as_of)]
    out: list[set[str]] = [set() for _ in clusters]
    for s, d in zip(f["src"], f["dst"]):
        if s in owner and d not in owner:
            out[owner[s]].add(d)
    return out


def past_forwarding(clusters: list[list[str]], known: pd.DataFrame, as_of) -> np.ndarray:
    """Mốc khắt khe của danh sách cụm: số lần cụm đã chuyển tiếp tiền ra ngoài trong 7 ngày qua."""
    owner = {a: i for i, c in enumerate(clusters) for a in c}
    t0 = utc(as_of) - RECENT
    past, rec = known[known["t"] <= t0], known[known["t"] > t0]
    out = np.zeros(len(clusters), int)
    if clusters and len(rec):
        f = rec[forwarded(past, rec, t0)]
        for s, d in zip(f["src"], f["dst"]):
            if s in owner and d not in owner:
                out[owner[s]] += 1
    return out


def days_with_new(known: pd.DataFrame) -> pd.Series:
    """Mốc khắt khe của danh sách tài khoản: số ngày từng có người nhận mới."""
    first = known.groupby(["src", "dst"], sort=False)["t"].min().reset_index()
    return first.assign(d=first["t"].dt.normalize()).drop_duplicates(["src", "d"]).groupby("src").size()


def average_precision(score, hit) -> float:
    """AP với các điểm bằng nhau gộp chung một bậc (giống scikit-learn)."""
    score, hit = np.asarray(score, float), np.asarray(hit, float)
    if hit.sum() == 0:
        return float("nan")
    o = np.argsort(-score, kind="stable")
    s, y = score[o], hit[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    precision, recall = tp / (last + 1), tp / hit.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_at(score, hit, k: int) -> float:
    o = np.argsort(-np.asarray(score, float), kind="stable")[:k]
    return float(np.asarray(hit, float)[o].mean())


# --------------------------------------------------------------------------
# Chấm một kỳ và điều kiện đạt của giai đoạn 2
# --------------------------------------------------------------------------
TARGETS = {"accounts": "Tài khoản sắp có thêm đối tác", "clusters": "Cụm sắp chuyển tiền ra ngoài"}
BASELINES = {"accounts": {"new_7d": "số đối tác mới trong 7 ngày qua", "new_days": "số ngày từng có đối tác mới"},
             "clusters": {"recent_outflow": "số giao dịch gửi đi trong 7 ngày qua",
                          "past_forward": "số lần chuyển tiền ra ngoài cụm trong 7 ngày qua"}}
MIN_NEW = 2


def score_period(ev: pd.DataFrame, fcst: dict, limit: int, finished: bool) -> dict:
    """Bảng cụm và tài khoản theo thứ hạng, kèm kết quả thật nếu kỳ dự báo đã kết thúc trong dữ liệu."""
    t = fcst["as_of"]
    known, future = window(ev, t, fcst["horizon_days"], limit)
    out7, new7 = recent_outflow(known, t), recent_new_counterparties(known, t)
    members = [c["members"] for c in fcst["clusters"]]
    clusters = pd.DataFrame({
        "rank": np.arange(1, len(members) + 1), "members": members, "size": [len(m) for m in members],
        "anpi": [c["scenarios_expanding"] + 1e-6 * c["mean_new"] for c in fcst["clusters"]],
        "recent_outflow": [int(out7.reindex(m).fillna(0).sum()) for m in members],
        "past_forward": past_forwarding(members, known, t),
        "patterns": [c["patterns"] for c in fcst["clusters"]]})
    accounts = pd.DataFrame(fcst["accounts"])
    accounts["rank"] = np.arange(1, len(accounts) + 1)
    accounts["anpi"] = accounts["score"]
    accounts["new_7d"] = new7.reindex(accounts["account"]).fillna(0).astype(int).to_numpy()
    accounts["new_days"] = days_with_new(known).reindex(accounts["account"]).fillna(0).astype(int).to_numpy()
    if not finished:
        return {"clusters": clusters, "accounts": accounts, "metrics": None, "known": known, "future": None}
    exp = cluster_expansion(members, known, future, t)
    clusters["new_accounts"] = [sorted(x) for x in exp]
    clusters["hit"] = [len(x) > 0 for x in exp]
    n_new = new_counterparties(known, future).reindex(accounts["account"]).fillna(0).astype(int)
    accounts["n_new"] = n_new.to_numpy()
    accounts["hit"] = accounts["n_new"] >= MIN_NEW
    metrics = {"as_of": t, "transactions_after": len(future)}
    old = set(zip(known["src"], known["dst"]))
    metrics["cluster_exits"] = int(sum(len(x) for x in exp))
    metrics["cluster_exits_new_partner"] = int(sum(all((a, y) not in old for a in m) for m, x in zip(members, exp) for y in x))
    for name, tab, k in (("clusters", clusters, 10), ("accounts", accounts, 100)):
        hit = tab["hit"].to_numpy()
        metrics[name] = {"n": len(tab), "hits": int(hit.sum()), "k": k, "base_rate": float(hit.mean()),
                         "ap": {c: average_precision(tab[c], hit) for c in ("anpi", *BASELINES[name])},
                         "top_k": {c: round(precision_at(tab[c], hit, k) * min(k, len(tab)))
                                   for c in ("anpi", *BASELINES[name])}}
    return {"clusters": clusters, "accounts": accounts, "metrics": metrics, "known": known, "future": future}


def gate(metrics: list[dict]) -> dict:
    """Điều kiện giai đoạn 2: so với TỪNG mốc, AP trung bình cao hơn VÀ hơn ở ít nhất 3/4 số kỳ.
    Không đạt thì web xếp theo mốc có AP trung bình cao nhất."""
    res = {}
    for name in TARGETS:
        a = np.array([m[name]["ap"]["anpi"] for m in metrics])
        ap = {"anpi": float(a.mean())}
        wins = {}
        for c in BASELINES[name]:
            b = np.array([m[name]["ap"][c] for m in metrics])
            ap[c], wins[c] = float(b.mean()), int((a > b).sum())
        passed = all(ap["anpi"] > ap[c] and wins[c] >= 0.75 * len(a) for c in BASELINES[name])
        res[name] = {"ap_mean": ap, "wins": wins, "periods": len(a), "passed": bool(passed),
                     "rank_by": "anpi" if passed else max(BASELINES[name], key=ap.get)}
    return res
