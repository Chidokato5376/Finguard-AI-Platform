"""Sinh giao dịch MÔ PHỎNG (synthetic) để kiểm định FA 2.0 Phase 8: thử độ bền, kiểm thử đầu-cuối, kịch bản demo.

Mọi dòng có `simulated = True` và tài khoản mang tiền tố «SIM». Đây KHÔNG phải dữ liệu thật hay dữ liệu AMLWorld.
Tham số (số tài khoản nguồn / đích, thời gian giữ tiền, số tầng, độ phân tán) dùng để kiểm tra phạm vi phát hiện
của engine, không mô tả hành vi rửa tiền thực tế.

Khung trả về có cột theo lược đồ chung của dự án: timestamp, account_id, counterparty_id, amount, currency, channel,
amount_usd, cùng cột phụ simulated, sim_pattern (tên mẫu được bơm, '' với giao dịch nền), sim_role.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-05 00:00")
CHANNELS = ["ach", "wire", "cheque", "credit card", "cash"]


def acct(bank: int, n: int) -> str:
    return f"SIM{bank:03d}_{n:08X}"


def _frame(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["timestamp", "account_id", "counterparty_id", "amount", "channel", "sim_pattern",
                                     "sim_role"])
    df["currency"] = "US Dollar"
    df["amount_usd"] = df["amount"].astype(float)
    df["simulated"] = True
    return df


def background(n_accounts: int = 400, days: int = 10, tx_per_day: int = 600, seed: int = 0) -> pd.DataFrame:
    """Giao dịch nền: người gửi / nhận theo phân bố lệch (vài tài khoản hoạt động nhiều), số tiền log-normal."""
    rng = np.random.default_rng(seed)
    n = days * tx_per_day
    w = rng.pareto(1.5, n_accounts) + 1
    w /= w.sum()
    src = rng.choice(n_accounts, n, p=w)
    dst = rng.choice(n_accounts, n, p=w)
    dst = np.where(dst == src, (dst + 1) % n_accounts, dst)
    t = START + pd.to_timedelta(np.sort(rng.uniform(0, days * 86400, n)), unit="s")
    amt = np.round(np.exp(rng.normal(7.0, 1.3, n)), 2)
    ch = rng.choice(CHANNELS, n, p=[0.6, 0.1, 0.1, 0.1, 0.1])
    rows = [(t[i].floor("min"), acct(1 + src[i] % 30, src[i]), acct(1 + dst[i] % 30, dst[i]), amt[i], ch[i], "", "")
            for i in range(n)]
    return _frame(rows)


def fan_in_fan_out(n_sources: int = 8, n_destinations: int = 8, hold_hours: float = 6.0, dispersion_hours: float = 12.0,
                   gather_hours: float = 12.0, start: pd.Timestamp | None = None, amount: float = 9_000.0, seed: int = 1,
                   tag: str = "A") -> pd.DataFrame:
    """Kịch bản A: nhiều nguồn → một tài khoản trung gian → nhiều đích.
    gather_hours: khoảng thời gian các nguồn chuyển vào; hold_hours: từ khoản vào cuối đến khoản ra đầu;
    dispersion_hours: khoảng thời gian rải các khoản ra (độ phân tán theo thời gian)."""
    rng = np.random.default_rng(seed)
    t0 = (start or START + pd.Timedelta(days=6)).floor("min")
    hub = acct(900, 0xA000 + seed)
    rows = []
    t_in = np.sort(rng.uniform(0, gather_hours * 3600, n_sources))
    for i in range(n_sources):
        rows.append((t0 + pd.Timedelta(seconds=float(t_in[i])), acct(901, 0xA100 + 64 * seed + i), hub,
                     round(amount * rng.uniform(0.9, 1.1), 2), "ach", f"{tag}:fan_in", "source"))
    total = sum(r[3] for r in rows)
    t1 = t0 + pd.Timedelta(seconds=float(t_in[-1])) + pd.Timedelta(hours=hold_hours)
    t_out = np.sort(rng.uniform(0, max(dispersion_hours, 1e-3) * 3600, n_destinations))
    for j in range(n_destinations):
        rows.append((t1 + pd.Timedelta(seconds=float(t_out[j])), hub, acct(902, 0xA800 + 64 * seed + j),
                     round(0.97 * total / n_destinations * rng.uniform(0.95, 1.05), 2), "ach", f"{tag}:fan_out",
                     "destination"))
    df = _frame(rows)
    df["timestamp"] = df["timestamp"].dt.floor("min")
    return df


def layered_chain(n_layers: int = 3, width: int = 2, hold_hours: float = 2.0, start: pd.Timestamp | None = None,
                  amount: float = 50_000.0, seed: int = 2, tag: str = "B") -> pd.DataFrame:
    """Kịch bản B: một nguồn → n_layers tầng trung gian (mỗi tầng `width` tài khoản, nhiều đường đi) → một đích.
    Mỗi tài khoản chuyển tiếp nhanh (sau hold_hours) phần lớn số tiền nhận được sang 1–2 tài khoản tầng sau."""
    rng = np.random.default_rng(seed)
    t0 = (start or START + pd.Timedelta(days=7)).floor("min")
    layers = [[acct(910, 0xB000 + 64 * seed)]]
    for k in range(n_layers):
        layers.append([acct(911 + k, 0xB100 + 64 * seed + 8 * k + i) for i in range(width)])
    layers.append([acct(930, 0xBF00 + seed)])
    rows, held = [], {layers[0][0]: (t0, amount)}
    for k in range(len(layers) - 1):
        nxt = layers[k + 1]
        for a in layers[k]:
            if a not in held:
                continue
            t_a, amt = held[a]
            targets = nxt if len(nxt) == 1 else list(rng.choice(nxt, size=min(2, len(nxt)), replace=False))
            for j, b in enumerate(targets):
                part = round(0.98 * amt / len(targets), 2)
                t_b = t_a + pd.Timedelta(hours=hold_hours) + pd.Timedelta(minutes=int(rng.integers(1, 30)) + 7 * j)
                role = "source" if k == 0 else "intermediary"
                rows.append((t_b, a, b, part, "ach", f"{tag}:chain", role))
                prev = held.get(b)
                held[b] = (max(t_b, prev[0]) if prev else t_b, (prev[1] if prev else 0) + part)
    df = _frame(rows)
    df["timestamp"] = df["timestamp"].dt.floor("min")
    return df


def combine(*frames: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True).sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["sim_pattern"] = df["sim_pattern"].fillna("")
    return df


def to_amlworld_csv(df: pd.DataFrame, path) -> None:
    """Ghi theo định dạng CSV gốc của IBM AMLWorld để chạy qua đúng bộ nạp / kiểm tra dữ liệu của dự án.
    Cột nhãn 'Is Laundering' = 1 cho giao dịch thuộc mẫu được bơm (chỉ để đo, mô hình không đọc nhãn)."""
    bank = df["account_id"].str.split("_").str[0].str.removeprefix("SIM").astype(int)
    tbank = df["counterparty_id"].str.split("_").str[0].str.removeprefix("SIM").astype(int)
    fmt = df["channel"].map({"ach": "ACH", "wire": "Wire", "cheque": "Cheque", "credit card": "Credit Card",
                             "cash": "Cash", "bitcoin": "Bitcoin", "reinvestment": "Reinvestment"})
    out = pd.DataFrame({
        "Timestamp": df["timestamp"].dt.strftime("%Y/%m/%d %H:%M"), "From Bank": bank,
        "Account": df["account_id"].str.split("_").str[1], "To Bank": tbank,
        "Account.1": df["counterparty_id"].str.split("_").str[1], "Amount Received": df["amount"],
        "Receiving Currency": df["currency"], "Amount Paid": df["amount"], "Payment Currency": df["currency"],
        "Payment Format": fmt, "Is Laundering": (df["sim_pattern"] != "").astype(int)})
    out.to_csv(path, index=False, header=["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
                                          "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format",
                                          "Is Laundering"])
