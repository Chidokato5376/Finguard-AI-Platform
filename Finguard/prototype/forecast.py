"""Dự báo mạng lưới (ANPI 1.1) cho web: đọc gói đã tính sẵn, sinh lý do bằng lời và dữ liệu vẽ.

Chỉ đọc. Không nạp ANPI, không ghi gì vào điểm rủi ro hay hồ sơ. Gói do scripts/anpi_forecast.py --bundle dựng.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import pandas as pd

import core

FOLDER = core.BUNDLE / "network_forecast"
FILES = ("meta.json", "accounts.parquet", "clusters.parquet", "links.parquet")


def available() -> bool:
    return all((FOLDER / f).exists() for f in FILES)


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((FOLDER / "meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _tables() -> dict[str, pd.DataFrame]:
    t = {k: pd.read_parquet(FOLDER / f"{k}.parquet") for k in ("accounts", "clusters", "links")}
    for c in ("period", "owner", "src", "dst", "phase"):
        t["links"][c] = t["links"][c].astype(str)
    return t


def periods() -> list[dict]:
    """Kỳ mới nhất đứng đầu."""
    return sorted(meta()["periods"], key=lambda p: p["as_of"], reverse=True)


def period(as_of: str) -> dict:
    return next(p for p in meta()["periods"] if p["as_of"] == as_of)


def label(p: dict) -> str:
    a, b = pd.Timestamp(p["as_of"]), pd.Timestamp(p["until"])
    state = "đã có kết quả" if p["finished"] else "kỳ mới nhất, chưa có kết quả"
    return f"Lập {a:%d/%m %H:%M} · dự báo tới {b:%d/%m %H:%M} · {state}"


def accounts(as_of: str) -> pd.DataFrame:
    t = _tables()["accounts"]
    return t[t["period"] == as_of].reset_index(drop=True)


def clusters(as_of: str) -> pd.DataFrame:
    t = _tables()["clusters"]
    return t[t["period"] == as_of].reset_index(drop=True)


def links(as_of: str, owner: str) -> pd.DataFrame:
    t = _tables()["links"]
    return t[(t["period"] == as_of) & (t["owner"] == owner)].reset_index(drop=True)


def ranked_by_anpi(kind: str) -> bool:
    return meta()["gate"][kind]["rank_by"] == "anpi"


def account_reason(r) -> str:
    """Lý do bằng lời, chỉ dùng số đếm có thật tại lúc lập dự báo."""
    parts = []
    if r.new_7d:
        parts.append(f"{int(r.new_7d)} đối tác mới trong 7 ngày qua")
    parts.append(f"{int(r.new_days)} ngày từng mở đối tác mới")
    if r.days_since_new < 1.5:
        parts.append("lần gần nhất trong vòng 1 ngày" if r.days_since_new <= 1 else "lần gần nhất hơn 1 ngày trước")
    else:
        parts.append(f"lần gần nhất {core.dec(float(r.days_since_new), 1)} ngày trước")
    return "; ".join(parts)


def cluster_reason(r) -> str:
    if r.past_forward:
        return (f"đã chuyển tiền ra ngoài cụm {int(r.past_forward)} lần trong 7 ngày qua; "
                f"gửi đi {int(r.recent_outflow)} giao dịch")
    return f"chưa chuyển tiền ra ngoài cụm trong 7 ngày qua; gửi đi {int(r.recent_outflow)} giao dịch"


def verdict(r) -> str:
    return "Chờ kết quả" if pd.isna(r.hit) else "✅ Đúng" if bool(r.hit) else "❌ Sai"


def outcome_text(kind: str, r) -> str:
    """Điều đã xảy ra, hoặc "chờ kết quả" nếu kỳ chưa kết thúc trong dữ liệu."""
    n = r.n_new if kind == "accounts" else r.n_out
    if pd.isna(n):
        return "Chờ kết quả"
    what = "đối tác mới" if kind == "accounts" else "tài khoản nhận tiền ngoài cụm"
    return f"{verdict(r)} · {int(n)} {what}"


SHORT = {"new_7d": "Theo đối tác mới 7 ngày", "new_days": "Theo số ngày có đối tác mới",
         "recent_outflow": "Theo giao dịch gửi đi", "past_forward": "Theo lần chuyển ra ngoài"}


def history(kind: str) -> pd.DataFrame:
    """Đối chiếu từng kỳ đã kết thúc: số dự báo đúng trong nhóm đầu, ANPI và các cách đơn giản."""
    rows = []
    for p in sorted(meta()["periods"], key=lambda x: x["as_of"]):
        if not p["finished"]:
            continue
        m = p["metrics"][kind]
        k = min(m["k"], m["n"])
        rows.append({"Kỳ": f"{pd.Timestamp(p['as_of']):%d/%m}", "Tổng số": m["n"], "Thật sự xảy ra": m["hits"],
                     f"ANPI đúng trong {k} đầu": m["top_k"]["anpi"],
                     **{SHORT[c]: m["top_k"][c] for c in meta()["baselines"][kind]},
                     f"Chọn bừa {k}": core.dec(k * m["base_rate"], 1)})
    return pd.DataFrame(rows)


def account_layout(g: pd.DataFrame, account: str) -> dict[str, tuple[float, float, str]]:
    """Bên gửi ở trái, tài khoản ở giữa, đối tác nhận tiền ở phải; đối tác mới sau dự báo ở cột ngoài cùng."""
    new = sorted(set(g.loc[g["new"] & (g["src"] == account), "dst"]))
    out = sorted(set(g.loc[(g["src"] == account), "dst"]) - set(new))
    inn = sorted(set(g.loc[g["dst"] == account, "src"]) - set(out) - set(new))
    pos = {account: (0.0, 0.0, "center")}
    for names, x, role in ((inn, -1.0, "in"), (out, 1.0, "out"), (new, 1.7, "new")):
        for i, a in enumerate(names):
            y = 0.0 if len(names) == 1 else 1 - 2 * i / (len(names) - 1)
            bend = 0.25 * math.cos(y * math.pi / 2) * (1 if x > 0 else -1)
            pos[a] = (x + bend, y, role)
    return pos
