"""Ghi gói kết quả dự báo cho web: chỉ thứ hạng, lý do và đối chiếu. Không ghi điểm thô để không ai đọc nhầm thành xác suất."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast.bridge import utc
from src.forecast.outcomes import BASELINES, MIN_NEW, TARGETS

MAX_PARTNERS = 25


def _rank(tab: pd.DataFrame, by: str) -> pd.DataFrame:
    """Xếp theo ``by``; bằng nhau thì theo ANPI rồi mã tài khoản để luôn ra cùng một thứ tự."""
    t = tab.assign(_key=tab["account"] if "account" in tab else [m[0] for m in tab["members"]])
    t = t.sort_values([by, "anpi", "_key"], ascending=[False, False, True], kind="stable").drop(columns="_key")
    return t.assign(rank=np.arange(1, len(t) + 1)).reset_index(drop=True)


def _links(known: pd.DataFrame, future: pd.DataFrame | None, members: set[str], old: set) -> pd.DataFrame:
    """Quan hệ quanh một tài khoản hoặc một cụm: mỗi dòng là một cặp gửi → nhận."""
    parts = []
    for phase, d in (("trước", known), ("sau", future)):
        if d is None:
            continue
        x = d[d["src"].isin(members) | d["dst"].isin(members)]
        if not len(x):
            continue
        g = x.groupby(["src", "dst"], sort=True).agg(n=("t", "size"), usd=("amount_usd", "sum"), first=("t", "min"),
                                                     last=("t", "max")).reset_index()
        g["phase"] = phase
        g["new"] = [phase == "sau" and (s, t) not in old for s, t in zip(g["src"], g["dst"])]
        inside = g["src"].isin(members) & g["dst"].isin(members)
        g["_keep"] = np.where(g["new"], 0, np.where(inside, 1, np.where(g["src"].isin(members), 2, 3)))
        parts.append(g.sort_values(["_keep", "last", "src", "dst"], ascending=[True, False, True, True]).head(
            MAX_PARTNERS if phase == "trước" else 2 * MAX_PARTNERS).drop(columns="_keep"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def write(out: Path, cfg: dict, ev: pd.DataFrame, periods: list[dict], summary: dict) -> int:
    out.mkdir(parents=True, exist_ok=True)
    acc, clu, lnk, info = [], [], [], []
    for p in periods:
        f, s = p["forecast"], p["scored"]
        name = f["as_of"]
        known, future = s["known"], s["future"]
        done = future is not None
        old = set(zip(known["src"], known["dst"]))
        a = _rank(s["accounts"], summary["gate"]["accounts"]["rank_by"]).head(cfg["web"]["top_accounts"])
        acc.append(pd.DataFrame({
            "period": name, "rank": a["rank"], "account": a["account"], "new_1d": a["new_cp_1d"].astype(int),
            "new_3d": a["new_cp_3d"].astype(int), "new_7d": a["new_7d"], "new_days": a["new_days"],
            "partners": np.expm1(a["log_cp_total"]).round().astype(int), "tx_3d": a["tx_3d"].astype(int),
            "days_since_new": a["days_since_new"].round(1),
            "n_new": a["n_new"] if done else pd.array([pd.NA] * len(a), "Int64"),
            "hit": a["hit"] if done else pd.array([pd.NA] * len(a), "boolean")}).astype({"n_new": "Int64", "hit": "boolean"}))
        c = _rank(s["clusters"], summary["gate"]["clusters"]["rank_by"]).head(cfg["web"]["top_clusters"])
        ids = [f"CỤM-{i:02d}" for i in c["rank"]]
        clu.append(pd.DataFrame({
            "period": name, "rank": c["rank"], "cluster": ids, "size": c["size"], "members": [list(m) for m in c["members"]],
            "past_forward": c["past_forward"], "recent_outflow": c["recent_outflow"], "patterns": c["patterns"],
            "n_out": [len(x) for x in c["new_accounts"]] if done else pd.array([pd.NA] * len(c), "Int64"),
            "hit": c["hit"] if done else pd.array([pd.NA] * len(c), "boolean")}).astype({"n_out": "Int64", "hit": "boolean"}))
        for owner, members in [*((x, {x}) for x in a["account"]), *((i, set(m)) for i, m in zip(ids, c["members"]))]:
            g = _links(known, future, members, old)
            if len(g):
                lnk.append(g.assign(period=name, owner=owner))
        info.append({"as_of": name, "until": f"{utc(name) + pd.Timedelta(days=f['horizon_days']):%Y-%m-%dT%H:%M:%SZ}",
                     "finished": done, "transactions": len(known), "accounts": len(s["accounts"]),
                     "clusters": len(s["clusters"]), "metrics": s["metrics"], "input_sha256": f["input_sha256"]})
    links = pd.concat(lnk, ignore_index=True)
    links["usd"] = links["usd"].round(2)
    for c in ("period", "owner", "src", "dst", "phase"):
        links[c] = links[c].astype("category")
    pd.concat(acc, ignore_index=True).to_parquet(out / "accounts.parquet", index=False, compression="zstd")
    pd.concat(clu, ignore_index=True).to_parquet(out / "clusters.parquet", index=False, compression="zstd")
    links.to_parquet(out / "links.parquet", index=False, compression="zstd")
    (out / "meta.json").write_text(json.dumps({
        "source": "AMLWorld HI-Medium (IBM), phần train và val; một nhóm ngân hàng rút ngẫu nhiên",
        "layer": "dự báo từ dữ liệu mô phỏng công khai; không phải giao dịch thật và không phải kết luận về rửa tiền",
        "horizon_days": summary["horizon_days"], "min_new": MIN_NEW, "targets": TARGETS, "baselines": BASELINES,
        "gate": summary["gate"], "periods": info, "settings": periods[0]["forecast"]["settings"],
        "anpi_version": periods[0]["forecast"]["anpi_version"], "protocol_sha256": summary["protocol_sha256"],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return sum(x.stat().st_size for x in out.iterdir())
