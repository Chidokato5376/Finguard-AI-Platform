"""Chấm phần mô phỏng của ANPI: con số toàn mạng (giai đoạn 4) và kịch bản phong toả (giai đoạn 3).

Thực tế được tính ở đây, từ dữ liệu của FinGuard, độc lập với mã ANPI. Không ai quan sát được tương lai của một tài khoản
bị phong toả, nên phần phong toả chỉ chấm được câu hỏi: trong kỳ, tài khoản đó đã thật sự gửi bao nhiêu giao dịch cho đối
tác cũ? Đó là số sẽ bị chặn NẾU không ai đổi cách gửi tiền; phản ứng lách của khách hàng không được mô phỏng.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecast.bridge import utc
from src.forecast.outcomes import forwarded, window

STATS = {"transfers": "Số giao dịch", "new_pairs": "Số cặp gửi–nhận mới", "flows": "Số lần chuyển tiếp 85–100%",
         "max_out_degree": "Số giao dịch của tài khoản gửi nhiều nhất", "in_degree_gini": "Độ tập trung của bên nhận",
         "mean_log_amount": "Mức tiền trung bình (log)"}
COVERAGE, NEW_PAIR_ERROR, BETTER_SHARE, FREEZE_COVERAGE = (0.70, 0.90), 0.10, 0.75, 0.80
COUNT_BASELINES = {"last_3d": "3 ngày vừa qua", "last_7d": "7 ngày vừa qua chia đều",
                   "last_week": "đúng các ngày đó của tuần trước"}


def network_stats(known: pd.DataFrame, future: pd.DataFrame, as_of) -> dict[str, float]:
    """Sáu thống kê của những gì đã thật sự xảy ra trong kỳ."""
    n = pd.unique(pd.concat([known["src"], known["dst"]])).size
    old = set(zip(known["src"], known["dst"]))
    x = np.sort(future["dst"].value_counts().to_numpy(float))
    unseen = len(set(future["dst"]) - set(known["src"]) - set(known["dst"]))
    senders = len((set(future["src"]) - set(known["src"]) - set(known["dst"])) - set(future["dst"]))
    size = n + unseen + senders                                     # tài khoản có mặt trong mạng, kể cả không nhận gì
    ranks = np.arange(size - len(x) + 1, size + 1)
    return {"transfers": float(len(future)), "new_pairs": float(len(set(zip(future["src"], future["dst"])) - old)),
            "flows": float(forwarded(known, future, as_of).sum()),
            "max_out_degree": float(future["src"].value_counts().max()) if len(future) else 0.0,
            "in_degree_gini": float(((2 * ranks - size - 1) * x).sum() / (size * x.sum())) if len(x) else 0.0,
            "mean_log_amount": float(np.log(future["amount_usd"].clip(lower=1e-9)).mean()) if len(future) else 0.0}


def energy(samples: np.ndarray, actual: np.ndarray) -> float:
    """Điểm năng lượng (càng nhỏ càng tốt): phạt cả dự báo lệch lẫn khoảng quá rộng. Mỗi thống kê tính theo 10% giá trị thật."""
    scale = np.maximum(np.abs(actual) * 0.1, 1e-6)
    x, y = samples / scale, actual / scale
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    return float(np.linalg.norm(x - y, axis=1).mean() - d.sum() / (2 * len(x) ** 2))


def last_week(known: pd.DataFrame, as_of, horizon_days: float) -> pd.DataFrame:
    """Giao dịch của đúng các ngày đó tuần trước."""
    a = utc(as_of) - pd.Timedelta(days=7)
    return known[(known["t"] > a) & (known["t"] <= a + pd.Timedelta(days=horizon_days))]


def score_network(ev: pd.DataFrame, sim: dict, limit: int, end) -> list[dict]:
    rows = []
    for h, models in sim["samples"].items():
        t, days = sim["as_of"], float(h)
        if utc(t) + pd.Timedelta(days=days) > end:
            continue
        known, future = window(ev, t, days, limit)
        act = network_stats(known, future, t)
        y = np.array([act[k] for k in sim["stats"]])
        block = last_week(known, t, days)
        before = known[known["t"] <= utc(t) - pd.Timedelta(days=7)]
        week = network_stats(before, block, utc(t) - pd.Timedelta(days=7)) if len(before) else None
        r = {"as_of": t, "horizon_days": days, "actual": act, "last_week": week, "models": {}}
        for m, s in models.items():
            s = np.array(s)
            lo, mid, hi = np.quantile(s, [.1, .5, .9], axis=0)
            r["models"][m] = {"covered": {k: bool(lo[i] <= y[i] <= hi[i]) for i, k in enumerate(sim["stats"])},
                              "median": dict(zip(sim["stats"], mid.round(4).tolist())),
                              "lo": dict(zip(sim["stats"], lo.round(4).tolist())),
                              "hi": dict(zip(sim["stats"], hi.round(4).tolist())), "energy": energy(s, y)}
        rows.append(r)
    return rows


def network_gate(rows: list[dict]) -> dict:
    """Điều kiện giai đoạn 4, đúng như kế hoạch đã chốt."""
    cover = {m: float(np.mean([list(r["models"][m]["covered"].values()) for r in rows])) for m in rows[0]["models"]}
    en = {m: float(np.mean([r["models"][m]["energy"] for r in rows])) for m in rows[0]["models"]}
    long = max(r["horizon_days"] for r in rows)
    err = {m: float(np.mean([abs(r["models"][m]["median"]["new_pairs"] / r["actual"]["new_pairs"] - 1) for r in rows
                             if r["horizon_days"] == long])) for m in rows[0]["models"]}
    wins = sum(r["models"]["calendar"]["energy"] < r["models"]["replay"]["energy"] for r in rows)
    checks = {"coverage": COVERAGE[0] <= cover["calendar"] <= COVERAGE[1], "new_pairs": err["calendar"] <= NEW_PAIR_ERROR,
              "beats_replay": en["calendar"] < en["replay"] and wins >= BETTER_SHARE * len(rows)}
    week = [r for r in rows if r["last_week"]]
    return {"coverage80": cover, "new_pair_error": err, "energy": en, "wins_over_replay": int(wins), "cases": len(rows),
            "covered_by_stat": {k: float(np.mean([r["models"]["calendar"]["covered"][k] for r in rows])) for k in rows[0]["actual"]},
            "last_week_error": {k: float(np.mean([abs(r["last_week"][k] / r["actual"][k] - 1) for r in week]))
                                for k in ("transfers", "new_pairs")},
            "calendar_error": {k: float(np.mean([abs(r["models"]["calendar"]["median"][k] / r["actual"][k] - 1) for r in rows]))
                               for k in ("transfers", "new_pairs")},
            "checks": checks, "passed": all(checks.values())}


def sent_to_known(ev: pd.DataFrame, pairs: pd.MultiIndex) -> pd.Series:
    e = ev[pd.MultiIndex.from_frame(ev[["src", "dst"]]).isin(pairs)]
    return e.groupby("src").size()


def count_baselines(known: pd.DataFrame, as_of, horizon_days: float) -> pd.DataFrame:
    """Ba cách đơn giản để đoán số giao dịch một tài khoản sẽ gửi."""
    t = utc(as_of)
    r3, r7 = known[known["t"] > t - pd.Timedelta(days=horizon_days)], known[known["t"] > t - pd.Timedelta(days=7)]
    return pd.DataFrame({"last_3d": r3.groupby("src").size(), "last_7d": r7.groupby("src").size() * horizon_days / 7,
                         "last_week": last_week(known, as_of, horizon_days).groupby("src").size()}).fillna(0.0)


def score_freeze(ev: pd.DataFrame, as_of, acc: pd.DataFrame, horizon_days: float, limit: int) -> dict:
    """Số giao dịch sẽ bị chặn: mô phỏng và ba cách đơn giản, so với số đã thật sự gửi. Chỉ xét tài khoản có gửi trong 7 ngày."""
    known, future = window(ev, as_of, horizon_days, limit)
    active = known.loc[known["t"] > utc(as_of) - pd.Timedelta(days=7), "src"].unique()
    a = acc.set_index("account").reindex(active).fillna(0.0)
    base = count_baselines(known, as_of, horizon_days).reindex(active).fillna(0.0)
    y = sent_to_known(future, pd.MultiIndex.from_frame(known[["src", "dst"]].drop_duplicates())).reindex(active).fillna(0.0)
    return {"as_of": as_of, "accounts": len(a), "mae": {"anpi": float((a["blocked"] - y).abs().mean()),
                                                        **{c: float((base[c] - y).abs().mean()) for c in base}},
            "covered": float(((a["blocked_lo"] <= y) & (y <= a["blocked_hi"])).mean()),
            "distinct": float((a["blocked"] > a["partners_receive_sd"]).mean())}


def just_opened(known: pd.DataFrame, as_of, hours: float = 3) -> set[str]:
    """Tài khoản vừa gửi cho một đối tác mới trong vài giờ trước lúc lập: gần giống nhóm bị cảnh báo mà web chọn."""
    k = known.sort_values(["t", "txid"], kind="stable")
    new = k[~k.duplicated(["src", "dst"])]
    return set(new.loc[new["t"] > utc(as_of) - pd.Timedelta(hours=hours), "src"])


def score_range(ev: pd.DataFrame, as_of, acc: pd.DataFrame, horizon_days: float, limit: int, hours: float = 3) -> dict:
    """Chấm khoảng của ANPI trên nhóm ``just_opened`` (vòng hai). Điểm khoảng 80%: bề rộng cộng phạt 10 lần phần lệch ra ngoài."""
    known, future = window(ev, as_of, horizon_days, limit)
    who = sorted(just_opened(known, as_of, hours))
    a = acc.set_index("account").reindex(who).fillna(0.0)
    base = count_baselines(known, as_of, horizon_days).reindex(who).fillna(0.0)
    y = sent_to_known(future, pd.MultiIndex.from_frame(known[["src", "dst"]].drop_duplicates())).reindex(who).fillna(0.0)
    lo, hi = a["blocked_lo"].round(), a["blocked_hi"].round()                  # đúng như số hiện trên web
    inside, p = (lo <= y) & (y <= hi), base["last_week"]
    return {"as_of": str(as_of), "accounts": len(who), "senders": int((y > 0).sum()), "covered": float(inside.mean()),
            "covered_senders": float(inside[y > 0].mean()), "point_outside": float(((p < lo) | (p > hi)).mean()),
            "interval_score": float(((hi - lo) + 10 * (lo - y).clip(lower=0) + 10 * (y - hi).clip(lower=0)).mean()),
            "mae": {"anpi": float((a["blocked"] - y).abs().mean()), **{c: float((base[c] - y).abs().mean()) for c in base}}}


def freeze_gate(rows: list[dict]) -> dict:
    """Điều kiện giai đoạn 3: ANPI phải đoán sát hơn TỪNG cách đơn giản; không thì web lấy cách đơn giản tốt nhất làm con số
    chính. Khoảng dao động dùng được khi chứa số thật ở ít nhất 80% tài khoản. Tài khoản nào có tác động nhỏ hơn dao động
    giữa các lần mô phỏng thì web nói rõ là không kết luận được."""
    mae = {m: float(np.mean([r["mae"][m] for r in rows])) for m in rows[0]["mae"]}
    wins = {c: sum(r["mae"]["anpi"] < r["mae"][c] for r in rows) for c in COUNT_BASELINES}
    point = all(mae["anpi"] < mae[c] and wins[c] >= BETTER_SHARE * len(rows) for c in COUNT_BASELINES)
    covered = float(np.mean([r["covered"] for r in rows]))
    return {"mae": mae, "wins": wins, "periods": len(rows), "covered": covered,
            "distinct_share": float(np.mean([r["distinct"] for r in rows])), "point_passed": bool(point),
            "range_passed": covered >= FREEZE_COVERAGE, "point_by": "anpi" if point else min(COUNT_BASELINES, key=mae.get)}
