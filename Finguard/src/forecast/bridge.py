"""Chuẩn bị dữ liệu FinGuard cho ANPI.

Năm việc bắt buộc (docs: kế hoạch tích hợp ANPI 1.1):
  1. đổi mọi số tiền về USD;
  2. mã tài khoản đã ghép mã ngân hàng, giờ UTC, bỏ giao dịch tự chuyển;
  3. tách nhãn rửa tiền ra khỏi tệp gửi ANPI;
  4. cắt theo nhóm ngân hàng, tách riêng tài khoản quá lớn;
  5. chỉ gửi vụ đã được người duyệt xác nhận, kèm thời điểm xác nhận.

Mỗi kỳ dự báo có tệp riêng, chỉ gồm giao dịch tới đúng thời điểm lập: ANPI không có đường nào thấy dữ liệu sau đó.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_SPLITS = ("train", "val")
EVENT_COLUMNS = ["txid", "src", "dst", "t", "amount_usd"]
CONFIRMED_COLUMNS = ["account", "confirmed_at"]
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utc(value) -> pd.Timestamp:
    """Mốc thời gian UTC không kèm múi giờ (quy ước trong bảng dữ liệu FinGuard)."""
    t = pd.Timestamp(value)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def load_transactions(processed_dir: Path, splits=ALLOWED_SPLITS) -> pd.DataFrame:
    """Giao dịch HI-Medium đã xử lý. Tập test bị khóa nên mọi tên khác train/val đều bị từ chối."""
    bad = [s for s in splits if s not in ALLOWED_SPLITS]
    if bad:
        raise ValueError(f"Không được đọc phần dữ liệu {bad}: chỉ dùng {ALLOWED_SPLITS}")
    import pyarrow.parquet as pq

    parts = []
    for s in splits:
        d = pq.read_table(Path(processed_dir) / f"amlworld_{s}.parquet",
                          columns=["account_id", "counterparty_id", "timestamp", "amount", "currency", "label"]).to_pandas()
        for c in ("account_id", "counterparty_id"):
            d[c] = d[c].astype("string[pyarrow]")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def pick_banks(df: pd.DataFrame, before, target: int, seed: int, max_share: float = 0.02,
               exclude: set[str] | None = None) -> set[str]:
    """Rút ngẫu nhiên ngân hàng tới khi lát có đủ ``target`` giao dịch TRƯỚC mốc ``before``."""
    d = df[df["timestamp"] <= utc(before)]
    fb = pd.Categorical(d["account_id"].str.partition("_")[0])
    tb = pd.Categorical(d["counterparty_id"].str.partition("_")[0])
    cats = sorted(set(fb.categories) | set(tb.categories))
    fc, tc = fb.set_categories(cats).codes, tb.set_categories(cats).codes
    size = np.bincount(fc, minlength=len(cats)) + np.bincount(tc, minlength=len(cats))
    chosen, total = set(), 0
    for b in np.random.default_rng(seed).permutation(len(cats)):
        if size[b] > max_share * len(d) or cats[b] in (exclude or set()):
            continue
        chosen.add(str(cats[b]))
        total += int(size[b])
        if total >= target:
            return chosen
    raise ValueError(f"Không đủ ngân hàng để đạt {target:,} giao dịch (mới có {total:,})")


def build_view(df: pd.DataFrame, banks: set[str], rates: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sự kiện gửi ANPI, nhãn để chấm kết quả). Hai bảng chỉ nối được với nhau qua ``txid``."""
    d = df[df["account_id"] != df["counterparty_id"]]
    m = (d["account_id"].str.partition("_")[0].isin(banks) | d["counterparty_id"].str.partition("_")[0].isin(banks))
    return _view(d[m.to_numpy(dtype=bool)], rates)


def build_focal_view(df: pd.DataFrame, focal: set[str], as_of, rates: dict[str, float]) -> pd.DataFrame:
    """Vùng quanh một nhóm tài khoản, chỉ tới ``as_of``: mọi khoản nhóm đó gửi đi, và mọi khoản các đối tác của nhóm nhận
    được từ bất kỳ ai. Nhờ vậy tỷ trọng "đối tác nhận từ tài khoản này" được tính trên toàn bộ dòng tiền vào."""
    d = df[(df["timestamp"] <= utc(as_of)) & (df["account_id"] != df["counterparty_id"])]
    sent = d["account_id"].isin(focal)
    partners = set(d.loc[sent.to_numpy(dtype=bool), "counterparty_id"])
    return _view(d[(sent | d["counterparty_id"].isin(partners)).to_numpy(dtype=bool)], rates)[0]


def _view(d: pd.DataFrame, rates: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur = d["currency"].astype(str)
    missing = sorted(set(cur.unique()) - set(rates))
    if missing:
        raise ValueError(f"Thiếu tỷ giá USD cho: {missing}")
    v = pd.DataFrame({"src": d["account_id"].astype(str).to_numpy(), "dst": d["counterparty_id"].astype(str).to_numpy(),
                      "t": pd.to_datetime(d["timestamp"]).to_numpy(),
                      "amount_usd": (d["amount"].to_numpy(float) * cur.map(rates).to_numpy(float)).round(2),
                      "label": d["label"].astype(int).to_numpy()})
    v = v.sort_values(["t", "src", "dst", "amount_usd"], kind="stable").reset_index(drop=True)
    v.insert(0, "txid", [f"t{i:09d}" for i in range(len(v))])
    events = v[EVENT_COLUMNS].copy()
    check_events(events)
    return events, v[["txid", "label"]].copy()


def check_events(ev: pd.DataFrame) -> None:
    """Chặn dữ liệu sai trước khi gửi ANPI."""
    if list(ev.columns) != EVENT_COLUMNS:
        raise ValueError(f"Tệp gửi ANPI chỉ được có cột {EVENT_COLUMNS}, đang có {list(ev.columns)}")
    if ev.isna().any().any():
        raise ValueError("Có ô trống trong dữ liệu gửi ANPI")
    if (ev["src"] == ev["dst"]).any():
        raise ValueError("Còn giao dịch tự chuyển")
    if (ev["amount_usd"] < 0).any() or not np.isfinite(ev["amount_usd"]).all():
        raise ValueError("Số tiền USD không hợp lệ")
    if not ev["src"].str.contains("_").all() or not ev["dst"].str.contains("_").all():
        raise ValueError("Mã tài khoản phải ghép mã ngân hàng (dạng NGANHANG_SOTAIKHOAN)")
    if ev["txid"].duplicated().any():
        raise ValueError("Trùng mã giao dịch")


def hubs(ev: pd.DataFrame, as_of, limit: int) -> set[str]:
    """Tài khoản gửi hoặc nhận quá ``limit`` giao dịch, chỉ tính tới lúc lập dự báo."""
    known = ev[ev["t"] <= utc(as_of)]
    out = set()
    for c in ("src", "dst"):
        n = known[c].value_counts()
        out |= set(n[n > limit].index)
    return out


def known_at(ev: pd.DataFrame, as_of, limit: int) -> pd.DataFrame:
    """Phần dữ liệu ANPI được thấy ở một kỳ: giao dịch tới ``as_of``, đã tách tài khoản quá lớn."""
    h = hubs(ev, as_of, limit)
    return ev[(ev["t"] <= utc(as_of)) & ~ev["src"].isin(h) & ~ev["dst"].isin(h)]


def load_confirmed(path: Path | None, as_of) -> pd.DataFrame:
    """Vụ đã được NGƯỜI DUYỆT xác nhận trước ``as_of``. Không có tệp → danh sách rỗng (không lấy từ nhãn)."""
    if path is None:
        return pd.DataFrame(columns=CONFIRMED_COLUMNS)
    d = pd.read_csv(path, dtype={"account": str, "approved_by": str})
    need = [*CONFIRMED_COLUMNS, "approved_by"]
    if any(c not in d.columns for c in need):
        raise ValueError(f"Tệp vụ đã xác nhận cần các cột {need}")
    if d["approved_by"].fillna("").str.strip().eq("").any():
        raise ValueError("Có vụ chưa ghi người duyệt")
    d["confirmed_at"] = [utc(x) for x in d["confirmed_at"]]
    return d.loc[d["confirmed_at"] <= utc(as_of), CONFIRMED_COLUMNS].reset_index(drop=True)


def write_period(ev: pd.DataFrame, as_of, limit: int, folder: Path, confirmed: pd.DataFrame | None = None) -> dict:
    """Ghi tệp đầu vào của một kỳ và bản kê để đối soát."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    k = known_at(ev, as_of, limit)
    check_events(k)
    assert k["t"].max() <= utc(as_of)
    k.assign(t=k["t"].dt.strftime(TIME_FORMAT)).to_csv(folder / "events.csv", index=False, lineterminator="\n")
    conf = load_confirmed(None, as_of) if confirmed is None else confirmed
    conf.assign(confirmed_at=[utc(x).strftime(TIME_FORMAT) for x in conf["confirmed_at"]]).to_csv(
        folder / "confirmed.csv", index=False, lineterminator="\n")
    meta = {"as_of": utc(as_of).strftime(TIME_FORMAT), "transactions": len(k),
            "accounts": int(pd.unique(pd.concat([k["src"], k["dst"]])).size),
            "separated_accounts": len(hubs(ev, as_of, limit)), "confirmed_cases": len(conf),
            "events_sha256": hashlib.sha256((folder / "events.csv").read_bytes()).hexdigest()}
    (folder / "input.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
