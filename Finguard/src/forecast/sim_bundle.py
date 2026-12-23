"""Gói kịch bản phong toả cho web: mọi tài khoản dính cảnh báo trong khung 3 giờ đang hiển thị.

Con số chính theo cách đã thắng ở lát xác nhận (đếm lại đúng các ngày đó của tuần trước); ANPI cho khoảng dao động và cho biết
tác động có vượt dao động hay không. Chỉ ghi số đếm giao dịch, không ghi điểm hay xác suất.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.forecast import bridge, simulation

FILES = ("simulation.json", "freeze.parquet", "freeze_partners.parquet")


def alerted_accounts(root: Path) -> set[str]:
    """Hai đầu của mọi giao dịch bị cảnh báo, cùng thành viên các cụm cảnh báo trên web."""
    sys.path.insert(0, str(root / "prototype"))
    import core
    import inference

    d = core.sample()
    a = d[d["level"] != "low"]
    out = set(a["account_id"].astype(str)) | set(a["counterparty_id"].astype(str))
    for m in inference.alert_clusters()["members"]:
        out |= {str(x) for x in m}
    return out


def tables(ev: pd.DataFrame, as_of, acc: pd.DataFrame, par: pd.DataFrame, horizon_days: float, focal: set[str],
           point_by: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mỗi tài khoản một dòng, mỗi cặp tài khoản–đối tác một dòng)."""
    if point_by != "last_week":
        raise ValueError(f"Chưa hỗ trợ con số chính theo {point_by!r}")
    week = simulation.last_week(ev, as_of, horizon_days)
    pair, got = week.groupby(["src", "dst"]).size(), week.groupby("dst").size()
    usd = week.groupby("src")["amount_usd"].sum()
    p = par[par["account"].isin(focal)].copy()
    p["sent"] = pair.reindex(pd.MultiIndex.from_frame(p[["account", "partner"]])).fillna(0).astype(int).to_numpy()
    p["received"] = got.reindex(p["partner"]).fillna(0).astype(int).to_numpy()
    a = acc[acc["account"].isin(focal)].copy()
    s = p.groupby("account")
    a["blocked_point"] = s["sent"].sum().reindex(a["account"]).fillna(0).astype(int).to_numpy()
    a["partners_hit"] = p[p["sent"] > 0].groupby("account").size().reindex(a["account"]).fillna(0).astype(int).to_numpy()
    a["partners_point"] = s["received"].sum().reindex(a["account"]).fillna(0).astype(int).to_numpy()
    a["usd_point"] = usd.reindex(a["account"]).fillna(0).round(2).to_numpy()
    a["distinct"] = a["blocked"] > a["partners_receive_sd"]
    a["lo"], a["hi"] = a["blocked_lo"].round().astype(int), a["blocked_hi"].round().astype(int)
    a = a[["account", "blocked_point", "lo", "hi", "distinct", "partners", "partners_hit", "partners_point", "usd_point"]]
    a = a.sort_values(["blocked_point", "hi", "account"], ascending=[False, False, True], kind="stable").reset_index(drop=True)
    p = p[(p["sent"] > 0) | (p["from_account"] >= 0.5)]
    p = p[["account", "partner", "sent", "received"]].sort_values(["account", "sent", "received", "partner"],
                                                                  ascending=[True, False, True, True], kind="stable")
    return a, p.reset_index(drop=True)


def round_two(root: Path) -> dict:
    """Kết quả chạy lặp lại (PROTOCOL_SIMULATION_2.md) để web báo cáo; không đổi kết luận của vòng một."""
    folder = root / "reports/anpi_integration"
    gates = [(s, json.loads((folder / f"simulation_{s}.json").read_text(encoding="utf-8"))["network_gate"])
             for s in ("confirm2", "confirm3", "li")]
    rows = {f: [r for s in ("confirm3", "li")
                for r in json.loads((folder / f"freeze_noon_{s}.json").read_text(encoding="utf-8"))["periods"][f]]
            for f in ("midnight", "as_of")}
    m = rows["midnight"]
    n, k = sum(r["accounts"] for r in m), sum(r["senders"] for r in m)
    return {"network": [{"slice": s, "coverage80": g["coverage80"]["calendar"], "new_pair_error": g["new_pair_error"]["calendar"],
                         "energy": g["energy"]["calendar"], "replay": g["energy"]["replay"], "passed": g["passed"]} for s, g in gates],
            "freeze": {"accounts": n, "covered": sum(round(r["covered"] * r["accounts"]) for r in m), "senders": k,
                       "covered_senders": sum(round(r["covered_senders"] * r["senders"]) for r in m if r["senders"]),
                       "mae": {c: sum(r["mae"][c] * r["accounts"] for r in m) / n for c in ("anpi", "last_week")},
                       "better_periods": sum(a["interval_score"] < b["interval_score"] for a, b in zip(m, rows["as_of"])),
                       "periods": len(m)}}


def build(root: Path, cfg: dict, home: Path, run, read) -> int:
    report = root / "reports/anpi_integration/simulation_confirm2.json"
    if not report.exists():
        raise SystemExit("Chưa có kết quả lát xác nhận: chạy --slice confirm2 trước")
    rep = json.loads(report.read_text(encoding="utf-8"))
    as_of, h, limit = cfg["forecast"]["current"], cfg["forecast"]["horizon_days"], cfg["data"]["max_account_transactions"]
    folder = home / "work/cases" / f"sim_{bridge.utc(as_of):%Y%m%dT%H%M}"
    focal = alerted_accounts(root)
    processed = root / cfg["data"]["processed_dir"]
    rates = json.loads((processed / "scenarios/fx_rates.json").read_text(encoding="utf-8"))["rates"]
    ev = bridge.build_focal_view(bridge.load_transactions(processed, cfg["data"]["splits"]), focal, as_of, rates)
    meta = bridge.write_period(ev, as_of, limit, folder)
    (folder / "focal.txt").write_text("\n".join(sorted(focal)), encoding="utf-8")
    # Các tài khoản này được chọn VÌ bị cảnh báo sáng hôm đó, nên buổi sáng có nhiều cặp mới bất thường và làm lệch mô hình.
    # Vì vậy mô hình chỉ học tới 00:00 cùng ngày; kịch bản vẫn bắt đầu từ lúc lập dự báo.
    run(home, folder, cfg, True, fit_at=f"{bridge.utc(as_of).normalize():%Y-%m-%dT%H:%M:%SZ}")
    sim, acc, par = read(folder)
    a, p = tables(bridge.known_at(ev, as_of, limit), as_of, acc, par, h, focal, rep["freeze_gate"]["point_by"])
    out = root / "prototype/bundle/network_forecast"
    a.to_parquet(out / "freeze.parquet", index=False, compression="zstd")
    p.to_parquet(out / "freeze_partners.parquet", index=False, compression="zstd")
    info = {"as_of": sim["as_of"], "until": f"{bridge.utc(as_of) + pd.Timedelta(days=h):%Y-%m-%dT%H:%M:%SZ}", "horizon_days": h,
            "layer": "mô phỏng", "scenarios": sim["settings"]["scenarios"], "accounts_alerted": len(focal),
            "accounts_listed": len(a), "transactions": meta["transactions"], "input_sha256": sim["input_sha256"],
            "point_by": rep["freeze_gate"]["point_by"], "freeze_gate": rep["freeze_gate"], "network_gate": rep["network_gate"],
            "protocol_sha256": rep["protocol_sha256"], "round2": round_two(root)}
    (out / "simulation.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return sum((out / f).stat().st_size for f in FILES)
