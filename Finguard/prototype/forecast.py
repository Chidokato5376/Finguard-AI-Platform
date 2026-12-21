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


# ---------------------------------------------------------------- kịch bản phong toả (mô phỏng)
SIM_FILES = ("simulation.json", "freeze.parquet", "freeze_partners.parquet")


def freeze_available() -> bool:
    return all((FOLDER / f).exists() for f in SIM_FILES)


@lru_cache(maxsize=1)
def simulation() -> dict:
    return json.loads((FOLDER / "simulation.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _freeze() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(FOLDER / "freeze.parquet"), pd.read_parquet(FOLDER / "freeze_partners.parquet")


def freeze_accounts() -> pd.DataFrame:
    return _freeze()[0]


def freeze_row(account: str):
    """Dòng kịch bản của một tài khoản, hoặc None nếu tài khoản không nằm trong gói."""
    a = _freeze()[0]
    r = a[a["account"] == account]
    return next(r.itertuples()) if len(r) else None


def freeze_partners(account: str) -> pd.DataFrame:
    """Từng đối tác: nhận từ tài khoản này bao nhiêu giao dịch, còn lại bao nhiêu nếu phong toả."""
    p = _freeze()[1]
    p = p[(p["account"] == account) & (p["sent"] > 0)]
    return p.assign(rest=p["received"] - p["sent"]).reset_index(drop=True)


def freeze_verdict(r) -> tuple[str, str]:
    """(mức, câu kết luận). Mức: "clear" tác động rõ, "unclear" không phân biệt được, "none" không có gì để chặn."""
    if r.blocked_point == 0 and r.hi == 0:
        return "none", "Tài khoản này không gửi đều cho đối tác nào, nên mô phỏng không thấy giao dịch nào để chặn."
    if not r.distinct:
        return "unclear", ("Tác động **không phân biệt được** với dao động giữa các lần mô phỏng: các đối tác của tài khoản này nhận "
                           "tiền chủ yếu từ nơi khác, hoặc tài khoản gửi quá ít.")
    if not r.lo <= r.blocked_point <= r.hi:
        return "clear", (f"Tác động **lớn hơn dao động** giữa các lần mô phỏng, nhưng hai cách tính chưa khớp: tuần trước tài khoản gửi "
                         f"{int(r.blocked_point)} giao dịch, mô phỏng cho khoảng {int(r.lo)}–{int(r.hi)}.")
    return "clear", "Tác động **lớn hơn dao động** giữa các lần mô phỏng."


def network_repeats() -> pd.DataFrame:
    """Cùng một mô hình, không chỉnh lại, trên ba nhóm dữ liệu chưa dùng khi chỉnh."""
    name = {"confirm2": "HI-Medium, lần chấm chính", "confirm3": "HI-Medium, ngân hàng khác", "li": "LI-Medium, bộ dữ liệu khác"}
    return pd.DataFrame([{"Dữ liệu": name[r["slice"]], "Khoảng 80% chứa đúng": f"{core.dec(100 * r['coverage80'], 0)}%",
                          "Số cặp mới lệch": f"{core.dec(100 * r['new_pair_error'], 1)}%",
                          "Đủ ba điều kiện": "✅ Đạt" if r["passed"] else "❌ Không đạt"} for r in simulation()["round2"]["network"]])


def network_check() -> pd.DataFrame:
    """Kết quả ba điều kiện của phần mô phỏng toàn mạng trên lát xác nhận."""
    g = simulation()["network_gate"]
    ok = {True: "✅ Đạt", False: "❌ Không đạt"}
    return pd.DataFrame([
        {"Điều kiện": "Khoảng 80% chứa đúng 70–90% số lần", "ANPI gốc": f"{core.dec(100 * g['coverage80']['v11'], 0)}%",
         "Bản theo lịch": f"{core.dec(100 * g['coverage80']['calendar'], 0)}%", "Kết luận": ok[g["checks"]["coverage"]]},
        {"Điều kiện": "Số cặp mới lệch không quá 10%", "ANPI gốc": f"{core.dec(100 * g['new_pair_error']['v11'], 0)}%",
         "Bản theo lịch": f"{core.dec(100 * g['new_pair_error']['calendar'], 1)}%", "Kết luận": ok[g["checks"]["new_pairs"]]},
        {"Điều kiện": f"Hơn cách phát lại dữ liệu cũ (điểm {core.dec(g['energy']['replay'], 1)}, thấp hơn là tốt hơn)",
         "ANPI gốc": core.dec(g["energy"]["v11"], 1), "Bản theo lịch": core.dec(g["energy"]["calendar"], 1),
         "Kết luận": ok[g["checks"]["beats_replay"]]}])
