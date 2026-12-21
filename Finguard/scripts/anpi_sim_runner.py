"""Mô phỏng mạng và kịch bản phong toả cho MỘT kỳ. Chạy bằng Python của môi trường ANPI, không phải của FinGuard.

Vào:  <kỳ>/events.csv, input.json; tuỳ chọn <kỳ>/focal.txt (tài khoản cần chi tiết từng đối tác)
Ra:   <kỳ>/simulation.json     thống kê mạng của từng kịch bản (calendar: bản theo lịch; v11: bản gốc; replay: phát lại)
      <kỳ>/freeze_accounts.csv  mọi tài khoản từng gửi: số giao dịch sẽ bị chặn nếu phong toả
      <kỳ>/freeze_partners.csv  từng đối tác của các tài khoản trong focal.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DAY = 86400.0


def load(period: Path):
    from anpi.aml.proximity import EdgeArrays

    with (period / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = [(datetime.strptime(r["t"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp(), r["txid"],
                 r["src"], r["dst"], float(r["amount_usd"])) for r in csv.DictReader(f)]
    rows.sort()
    nodes = sorted({r[2] for r in rows} | {r[3] for r in rows})
    ix = {a: i for i, a in enumerate(nodes)}
    t = np.array([r[0] for r in rows])
    return EdgeArrays(nodes=nodes, index=ix, src=np.array([ix[r[2]] for r in rows]), dst=np.array([ix[r[3]] for r in rows]),
                      time=t, amount=np.array([r[4] for r in rows]), event_ids=[r[1] for r in rows], obs=t)


def freeze_tables(f, as_of: float, h: float, scenarios: int, seed: int, focal: set[str]):
    """So từng kịch bản khi có và khi không có giao dịch gửi đi của mỗi tài khoản, trên cùng một tương lai mô phỏng.
    Mô hình có thể khớp ở ``f.as_of`` sớm hơn ``as_of``; chỉ đếm giao dịch mô phỏng sau ``as_of``."""
    import scipy.sparse as sp
    from anpi.aml import netsim_calendar as nc

    n = f.n
    owner = np.repeat(np.arange(n), np.diff(f.start))
    paid = sp.csr_matrix((np.ones(len(owner)), (owner, f.partner)), (n, n))
    key = owner * n + f.partner                                             # đã sắp theo (người gửi, đối tác)
    want = np.isin(owner, [f.index[a] for a in focal if a in f.index])
    blocked, around = np.zeros((scenarios, n)), np.zeros((scenarios, n))
    inflow, pair = np.zeros(n), np.zeros(len(key))
    for k in range(scenarios):
        x = nc.simulate(f, h + (as_of - f.as_of) / DAY, seed * 100003 + k)
        m = (x["src"] < n) & (x["dst"] < n) & (x["time"] >= as_of)
        s, d = x["src"][m].astype(int), x["dst"][m].astype(int)
        got = np.bincount(d, minlength=n)
        around[k] = paid @ got
        inflow += got
        q = s * n + d
        pos = np.minimum(np.searchsorted(key, q), len(key) - 1)
        ok = key[pos] == q
        blocked[k] = np.bincount(s[ok], minlength=n)
        pair += np.bincount(pos[ok], minlength=len(key))
    sd = around.std(0)
    acc = [{"account": f.nodes[v], "blocked": round(float(blocked[:, v].mean()), 4),
            "blocked_lo": float(np.quantile(blocked[:, v], .1)), "blocked_hi": float(np.quantile(blocked[:, v], .9)),
            "partners_receive": round(float(around[:, v].mean()), 4), "partners_receive_sd": round(float(sd[v]), 4),
            "partners": int(f.start[v + 1] - f.start[v])}
           for v in np.flatnonzero(np.diff(f.start) > 0)]
    par = [{"account": f.nodes[owner[i]], "partner": f.nodes[f.partner[i]], "from_account": round(float(pair[i] / scenarios), 4),
            "partner_receives": round(float(inflow[f.partner[i]] / scenarios), 4)} for i in np.flatnonzero(want)]
    return acc, par


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anpi", required=True)
    ap.add_argument("--period", required=True)
    ap.add_argument("--horizons", default="1,3")
    ap.add_argument("--freeze-horizon", type=float, default=3.0)
    ap.add_argument("--scenarios", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-freeze", action="store_true")
    ap.add_argument("--fit-at", help="khớp mô hình bằng dữ liệu tới mốc này (mặc định: đúng lúc lập)")
    a = ap.parse_args()
    home, period = Path(a.anpi), Path(a.period)
    sys.path[:0] = [str(home), str(home / "experiments/v1_2/netsim_eval")]
    import harness as hn
    from anpi import __version__
    from anpi.aml import netsim, netsim_calendar as nc

    t0 = time.monotonic()
    meta = json.loads((period / "input.json").read_text(encoding="utf-8"))
    as_of, fit_at = (datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
                     for x in (meta["as_of"], a.fit_at or meta["as_of"]))
    if fit_at > as_of or (fit_at < as_of and not a.only_freeze):
        raise SystemExit("--fit-at phải sớm hơn lúc lập và chỉ dùng cùng --only-freeze")
    ea = load(period)
    f = nc.fit(ea, fit_at)
    out = {"as_of": meta["as_of"], "input_sha256": meta["events_sha256"], "anpi_version": __version__, "layer": "simulated",
           "settings": {"scenarios": a.scenarios, "seed": a.seed, "freeze_horizon": a.freeze_horizon,
                        "fit_at": a.fit_at or meta["as_of"],
                        "model": {k: getattr(f.cfg, k) for k in f.cfg.__dataclass_fields__}},
           "stats": list(hn.TOTALS), "samples": {}}
    if not a.only_freeze:
        known = {"src": ea.src, "dst": ea.dst, "time": ea.time, "amount": ea.amount}
        rec = ea.time > as_of - hn.FLOW_WINDOW
        prefix = {k: v[rec] for k, v in known.items()}
        was_new = hn.new_pair_flags(ea.src, ea.dst, ea.time, set())
        old = netsim.fit(ea, as_of)

        def totals(e):
            e["flow"] = hn.horizon_flows(prefix, e)
            size = max(ea.n, int(max(e["src"].max(), e["dst"].max())) + 1) if len(e["src"]) else ea.n   # kể cả tài khoản mới
            return [hn.totals(size, e)[k] for k in hn.TOTALS]

        for h in [float(x) for x in a.horizons.split(",")]:
            rng = np.random.default_rng(a.seed * 7 + int(h))
            out["samples"][f"{h:g}"] = {
                "calendar": [totals(nc.simulate(f, h, a.seed * 100003 + k)) for k in range(a.scenarios)],
                "v11": [totals(netsim.simulate(old, h, a.seed * 100003 + k)) for k in range(min(a.scenarios, 30))],
                "replay": [totals(x) for x in hn.replay_samples(known, as_of, h, a.scenarios, rng, was_new)]}
    (period / "simulation.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    focal = period / "focal.txt"
    names = set(focal.read_text(encoding="utf-8").split()) if focal.exists() else set()
    acc, par = freeze_tables(f, as_of, a.freeze_horizon, a.scenarios, a.seed, names)
    write_csv(period / "freeze_accounts.csv", acc, ["account", "blocked", "blocked_lo", "blocked_hi", "partners_receive",
                                                    "partners_receive_sd", "partners"])
    write_csv(period / "freeze_partners.csv", par, ["account", "partner", "from_account", "partner_receives"])
    print(f"{meta['as_of']}: {len(ea.src):,} giao dịch, {len(acc):,} tài khoản gửi, {time.monotonic() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
