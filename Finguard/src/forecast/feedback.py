"""Vòng phản hồi (giai đoạn 5): lấy vụ ĐÃ ĐƯỢC NGƯỜI PHÊ DUYỆT từ cơ sở dữ liệu hồ sơ để gửi lại cho ANPI, và sổ theo dõi độ đúng.

Cơ sở dữ liệu hồ sơ chỉ được mở để đọc. Hồ sơ minh họa không bao giờ được coi là vụ đã xác nhận.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

COLUMNS = ["account", "confirmed_at", "approved_by"]
MIN_CONFIRMED = 30          # dưới mức này thì chưa chấm riêng phần rửa tiền; phép thử 19/12 với 15–20 ca mỗi kỳ không kết luận được

_SQL = """
SELECT a.account_id AS account, r.created_at AS confirmed_at, r.approver_id AS approved_by, c.is_demo AS is_demo
FROM cases c JOIN case_accounts a ON a.case_id = c.case_id
JOIN approval_records r ON r.approval_id = (SELECT MAX(approval_id) FROM approval_records
                                            WHERE case_id = c.case_id AND decision IN ('approve', 'reject', 'return'))
WHERE c.conclusion = 'STR' AND r.decision = 'approve' AND c.merged_into IS NULL
"""


def approved_accounts(db: Path) -> tuple[pd.DataFrame, int]:
    """(tài khoản thuộc vụ đã duyệt kết luận STR, số tài khoản minh họa đã bỏ qua). Một tài khoản ở nhiều vụ lấy lần duyệt sớm nhất.
    Giờ duyệt trong CSDL là giờ máy; cầu nối đọc như UTC, tức muộn hơn thực tế ở Việt Nam, nên không bao giờ lộ vụ sớm."""
    db = Path(db)
    if not db.exists():
        return pd.DataFrame(columns=COLUMNS), 0
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        d = pd.read_sql(_SQL, con)
    finally:
        con.close()
    real = d[d["is_demo"] == 0].sort_values(["confirmed_at", "account"], kind="stable").drop_duplicates("account")
    return real[COLUMNS].reset_index(drop=True), int(d.loc[d["is_demo"] != 0, "account"].nunique())


def track_record(summary: dict) -> pd.DataFrame:
    """Mỗi kỳ đã có kết quả một dòng cho mỗi danh sách, kèm cờ nhắc khi ANPI kém cách đơn giản tốt nhất của kỳ đó."""
    rows = []
    for p in summary["periods"]:
        for kind in ("accounts", "clusters"):
            m = p[kind]
            simple = {k: v for k, v in m["ap"].items() if k != "anpi"}
            best = max(simple, key=simple.get)
            rows.append({"as_of": p["as_of"], "list": kind, "items": m["n"], "happened": m["hits"], "top": m["k"],
                         "anpi_correct": m["top_k"]["anpi"], "simple_correct": m["top_k"][best], "anpi_ap": round(m["ap"]["anpi"], 4),
                         "simple_ap": round(simple[best], 4), "simple": best, "anpi_behind": m["ap"]["anpi"] < simple[best]})
    return pd.DataFrame(rows)


def merge_record(path: Path, new: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Ghi vào sổ; chạy lại cùng một lát và kỳ thì thay dòng cũ, không nhân đôi."""
    new = new.assign(slice=slice_name)
    if Path(path).exists():
        old = pd.read_csv(path)
        same = old.set_index(["slice", "as_of", "list"]).index.isin(new.set_index(["slice", "as_of", "list"]).index)
        new = pd.concat([old[~same], new], ignore_index=True)
    new = new[["slice", *[c for c in new.columns if c != "slice"]]].sort_values(["slice", "as_of", "list"], ignore_index=True)
    new.to_csv(path, index=False, lineterminator="\n")
    return new
