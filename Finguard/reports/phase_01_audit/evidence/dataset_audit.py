"""Phase 1 — kiểm toán dữ liệu AMLWorld (CHỈ ĐỌC). Ghi kết quả ra JSON trong scratchpad.

python -X utf8 dataset_audit.py <thư mục chứa CSV gốc> <thư mục Finguard> <file JSON ra>
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW, REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency",
        "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
DT = {"Timestamp": str, "From Bank": str, "Account": str, "To Bank": str, "Account.1": str,
      "Amount Received": np.float64, "Receiving Currency": "category", "Amount Paid": np.float64,
      "Payment Currency": "category", "Payment Format": "category", "Is Laundering": np.int8}


def q(a: np.ndarray) -> dict:
    qs = [0, .01, .25, .5, .75, .99, .999, 1]
    return {str(k): float(v) for k, v in zip(qs, np.quantile(a, qs))}


def raw_trans(name: str) -> dict:
    t0 = time.time()
    path = RAW / f"{name}_Trans.csv"
    header = path.open(encoding="utf-8").readline().strip().split(",")
    n = 0
    miss = Counter()
    hashes, recv, paid, ts_min, ts_max = [], [], [], None, None
    fmt, rcur, pcur, fmt_pos = Counter(), Counter(), Counter(), Counter()
    pos = selfx = fx = bad_ts = nonpos_amt = 0
    senders, receivers, banks = set(), set(), set()
    day_n, day_pos = Counter(), Counter()
    for ch in pd.read_csv(path, header=0, names=COLS, dtype=DT, chunksize=2_000_000):
        n += len(ch)
        for c, v in ch.isna().sum().items():
            miss[c] += int(v)
        hashes.append(pd.util.hash_pandas_object(ch, index=False).to_numpy())
        recv.append(ch["Amount Received"].to_numpy(np.float64))
        paid.append(ch["Amount Paid"].to_numpy(np.float64))
        ts = pd.to_datetime(ch["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")
        bad_ts += int(ts.isna().sum())
        mn, mx = ts.min(), ts.max()
        ts_min = mn if ts_min is None or mn < ts_min else ts_min
        ts_max = mx if ts_max is None or mx > ts_max else ts_max
        y = ch["Is Laundering"].to_numpy()
        pos += int(y.sum())
        fmt.update(ch["Payment Format"].astype(str).value_counts().to_dict())
        fmt_pos.update(ch.loc[y == 1, "Payment Format"].astype(str).value_counts().to_dict())
        rcur.update(ch["Receiving Currency"].astype(str).value_counts().to_dict())
        pcur.update(ch["Payment Currency"].astype(str).value_counts().to_dict())
        s = ch["From Bank"] + "_" + ch["Account"]
        r = ch["To Bank"] + "_" + ch["Account.1"]
        senders.update(s.unique())
        receivers.update(r.unique())
        banks.update(ch["From Bank"].unique())
        banks.update(ch["To Bank"].unique())
        selfx += int((s == r).sum())
        fx += int((ch["Receiving Currency"].astype(str) != ch["Payment Currency"].astype(str)).sum())
        nonpos_amt += int(((ch["Amount Paid"] <= 0) | (ch["Amount Received"] <= 0)).sum())
        d = ts.dt.date.astype(str)
        day_n.update(d.value_counts().to_dict())
        day_pos.update(d[y == 1].value_counts().to_dict())
    h = np.concatenate(hashes)
    uniq, cnt = np.unique(h, return_counts=True)
    recv, paid = np.concatenate(recv), np.concatenate(paid)
    return {
        "file": path.name, "bytes": path.stat().st_size, "rows": n, "columns": len(header), "header": header,
        "missing": dict(miss), "duplicate_rows_extra": int((cnt - 1).sum()), "duplicate_groups": int((cnt > 1).sum()),
        "timestamp_min": str(ts_min), "timestamp_max": str(ts_max), "bad_timestamps": bad_ts,
        "laundering_pos": pos, "laundering_rate": pos / n,
        "amount_received_quantiles": q(recv), "amount_paid_quantiles": q(paid), "nonpositive_amount_rows": nonpos_amt,
        "payment_format": dict(fmt), "payment_format_pos": dict(fmt_pos),
        "receiving_currency": dict(rcur), "payment_currency": dict(pcur), "fx_rows": fx, "self_transfer_rows": selfx,
        "unique_senders": len(senders), "unique_receivers": len(receivers),
        "unique_accounts": len(senders | receivers), "unique_banks": len(banks),
        "rows_per_day": dict(sorted(day_n.items())), "pos_per_day": dict(sorted(day_pos.items())),
        "seconds": time.time() - t0,
    }


def patterns(name: str) -> dict:
    path = RAW / f"{name}_Patterns.txt"
    attempts, cur, sizes = Counter(), None, {}
    lines = 0
    detail = Counter()
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", line)
            cur = m.group(1) if m else "?"
            attempts[cur] += 1
            sizes.setdefault(cur, []).append(0)
            detail[line.split(":", 1)[-1].strip()[:40]] += 0
        elif line.startswith("END LAUNDERING ATTEMPT"):
            cur = None
        elif line and cur:
            sizes[cur][-1] += 1
            lines += 1
    return {"attempts": dict(attempts), "tx_in_attempts": lines,
            "tx_per_attempt": {k: {"mean": float(np.mean(v)), "min": int(np.min(v)), "max": int(np.max(v)),
                                   "total": int(np.sum(v))} for k, v in sizes.items()}}


def accounts(name: str) -> dict:
    a = pd.read_csv(RAW / f"{name}_accounts.csv", dtype=str)
    per = a.groupby("Entity ID").size()
    return {"rows": len(a), "columns": list(a.columns), "unique_entities": int(per.size),
            "accounts_per_entity": {"mean": float(per.mean()), "max": int(per.max()),
                                    "share_entities_multi_account": float((per > 1).mean())},
            "missing": {k: int(v) for k, v in a.isna().sum().items()}}


def processed(dirname: str) -> dict:
    out = {}
    for split in ("train", "val", "test"):
        p = REPO / "data" / dirname / f"amlworld_{split}.parquet"
        if not p.exists():
            continue
        cols = ["timestamp", "label", "eval_universe", "laundering_pattern", "device_id", "ip_country",
                "is_synthetic_field", "amount", "channel"]
        t = pq.read_table(p, columns=cols).to_pandas()
        schema = pq.ParquetFile(p).schema_arrow
        t["laundering_pattern"] = t["laundering_pattern"].astype("object").fillna("").astype(str)
        y = t["label"].fillna(False).astype(bool)
        u = t["eval_universe"].fillna(True).astype(bool)
        out[split] = {
            "rows": len(t), "columns": len(schema.names), "dtypes": {f.name: str(f.type) for f in schema},
            "pos": int(y.sum()), "rate": float(y.mean()), "eval_universe_rows": int(u.sum()),
            "pos_in_universe": int((y & u).sum()),
            "time_min": str(t["timestamp"].min()), "time_max": str(t["timestamp"].max()),
            "missing_selected": {c: int(t[c].isna().sum()) for c in cols},
            "device_id_nonnull": int(t["device_id"].notna().sum()), "ip_country_nonnull": int(t["ip_country"].notna().sum()),
            "is_synthetic_field_true": int(t["is_synthetic_field"].astype("object").fillna(False).astype(bool).sum()),
            "pattern_counts": t["laundering_pattern"].fillna("").replace("", "<none>").value_counts().to_dict(),
            "pattern_on_negative_rows": int((t["laundering_pattern"].fillna("") != "").sum() - (
                (t["laundering_pattern"].fillna("") != "") & y).sum()),
        }
        del t
    return out


res = {}
for name, pdir in (("HI-Small", "processed_aml_v2"), ("HI-Medium", "processed_hi_medium")):
    print("audit", name, flush=True)
    res[name] = {"raw": raw_trans(name), "patterns": patterns(name), "accounts": accounts(name),
                 "processed_dir": pdir, "processed": processed(pdir)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("done", flush=True)
