"""Phase 1 — đặc điểm từng 'vụ rửa tiền' trong *_Patterns.txt (CHỈ ĐỌC)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SPLITS = {"HI-Small": ("2022-09-07 14:52", "2022-09-09 03:14", "2022-09-10 23:59"),
          "HI-Medium": ("2022-09-12 14:19", "2022-09-15 01:24", "2022-09-16 23:59")}


def attempts(name):
    rows, kind, aid = [], None, 0
    for line in (RAW / f"{name}_Patterns.txt").open(encoding="utf-8"):
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            kind = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", line).group(1)
            aid += 1
        elif line.startswith("END"):
            kind = None
        elif line and kind:
            p = line.split(",")
            rows.append((aid, kind, p[0], p[1] + "_" + p[2], p[3] + "_" + p[4], float(p[7])))
    df = pd.DataFrame(rows, columns=["attempt", "kind", "ts", "src", "dst", "amount"])
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    return df


def split_of(ts, b):
    b = [pd.Timestamp(x) for x in b]
    return np.where(ts <= b[0], "train", np.where(ts <= b[1], "val", np.where(ts <= b[2], "test", "tail")))


res = {}
for name, bounds in SPLITS.items():
    df = attempts(name)
    df["split"] = split_of(df["ts"], bounds)
    per = []
    for (aid, kind), g in df.groupby(["attempt", "kind"]):
        g = g.sort_values("ts")
        acc = set(g["src"]) | set(g["dst"])
        both = set(g["src"]) & set(g["dst"])  # trung gian: vừa nhận vừa gửi trong vụ
        hold = []
        for m in both:
            tin = g.loc[g["dst"] == m, "ts"]
            tout = g.loc[g["src"] == m, "ts"]
            later = tout[tout >= tin.min()]
            if len(later):
                hold.append((later.min() - tin.min()).total_seconds() / 3600)
        per.append({"kind": kind, "n_tx": len(g), "n_accounts": len(acc), "n_intermediaries": len(both),
                    "hours": (g["ts"].max() - g["ts"].min()).total_seconds() / 3600,
                    "hold_h": float(np.median(hold)) if hold else np.nan,
                    "n_splits": g["split"].nunique(), "splits": "+".join(sorted(g["split"].unique()))})
    p = pd.DataFrame(per)
    summ = {}
    for kind, g in p.groupby("kind"):
        summ[kind] = {"attempts": len(g), "tx_median": float(g["n_tx"].median()),
                      "accounts_median": float(g["n_accounts"].median()),
                      "intermediaries_median": float(g["n_intermediaries"].median()),
                      "share_with_intermediary": float((g["n_intermediaries"] > 0).mean()),
                      "duration_h_median": float(g["hours"].median()), "duration_h_p90": float(g["hours"].quantile(.9)),
                      "hold_h_median": float(g["hold_h"].median()) if g["hold_h"].notna().any() else None,
                      "cross_split_share": float((g["n_splits"] > 1).mean())}
    res[name] = {"by_kind": summ, "attempts_total": len(p), "cross_split_attempts": int((p["n_splits"] > 1).sum()),
                 "cross_split_combos": p.loc[p["n_splits"] > 1, "splits"].value_counts().to_dict()}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
