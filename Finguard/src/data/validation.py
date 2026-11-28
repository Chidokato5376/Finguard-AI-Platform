"""FA 2.0 Phase 2 — kiểm tra chất lượng dữ liệu AMLWorld (CHỈ ĐỌC, không sửa dữ liệu).

Hai tầng:
  * validate_raw_csv: file `*_Trans.csv` gốc — lược đồ, thiếu, trùng, thời điểm, số tiền, định
    danh, kiểu dữ liệu, quan hệ giữa các trường, thứ tự thời gian. Đọc theo khối nên chạy được
    với HI-Medium (32 triệu dòng, ~2–3 phút).
  * validate_processed: các split đã xử lý — khớp số dòng / số nhãn với file gốc, thứ tự thời
    gian giữa split, vũ trụ chấm điểm, độ thẳng hàng của kho đặc trưng kịch bản.

Mỗi phép kiểm trả về {status: PASS | WARN | FAIL | INFO, value, detail}. Không phép kiểm nào
xóa hay sửa dòng: dữ liệu AMLWorld không có mã giao dịch, nên "trùng" không thể phân biệt với
hai giao dịch hợp lệ giống hệt nhau trong cùng phút — chỉ báo cáo.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAW_COLUMNS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
               "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
RAW_HEADER = ["timestamp", "from bank", "account", "to bank", "account", "amount received",
              "receiving currency", "amount paid", "payment currency", "payment format", "is laundering"]
KNOWN_FORMATS = {"ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"}
KNOWN_CURRENCIES = {"Australian Dollar", "Bitcoin", "Brazil Real", "Canadian Dollar", "Euro", "Mexican Peso",
                    "Ruble", "Rupee", "Saudi Riyal", "Shekel", "Swiss Franc", "UK Pound", "US Dollar",
                    "Yen", "Yuan"}
BANK_RE = re.compile(r"^\d+$")
ACCOUNT_RE = re.compile(r"^[0-9A-F]+$")
TS_FORMAT = "%Y/%m/%d %H:%M"
#: Ngày có ít hơn tỷ lệ này so với ngày trung vị là "ngày đuôi" (bộ sinh tắt giao dịch hợp lệ).
TAIL_DAY_SHARE = 0.01


def check(status: str, value, detail: str = "") -> dict:
    return {"status": status, "value": value, "detail": detail}


def validate_raw_csv(path: str | Path, chunksize: int = 2_000_000) -> dict:
    path = Path(path)
    started = time.monotonic()
    header = [re.sub(r"\.\d+$", "", c.strip().lower()) for c in pd.read_csv(path, nrows=0).columns]
    report: dict = {"file": path.name, "bytes": path.stat().st_size}
    if header != RAW_HEADER:
        report["checks"] = {"schema": check("FAIL", header, f"mong đợi {RAW_HEADER}")}
        return report

    n = 0
    missing = Counter()
    hashes = []
    bad_ts = nonpos = nonfinite = bad_bank = bad_account = bad_label = 0
    unknown_fmt, unknown_cur = Counter(), Counter()
    same_cur_mismatch = self_transfer = inversions = 0
    prev_last = None
    ts_min = ts_max = None
    day_rows, day_pos = Counter(), Counter()
    for chunk in pd.read_csv(path, header=0, names=RAW_COLUMNS, dtype=str, chunksize=chunksize,
                             keep_default_na=False, na_values=[""]):
        n += len(chunk)
        for column, value in chunk.isna().sum().items():
            missing[column] += int(value)
        hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())

        ts = pd.to_datetime(chunk["Timestamp"], format=TS_FORMAT, errors="coerce")
        bad_ts += int(ts.isna().sum())
        valid_ts = ts.dropna()
        if len(valid_ts):
            ts_min = valid_ts.min() if ts_min is None else min(ts_min, valid_ts.min())
            ts_max = valid_ts.max() if ts_max is None else max(ts_max, valid_ts.max())
            values = valid_ts.to_numpy()
            inversions += int((values[1:] < values[:-1]).sum())
            if prev_last is not None and values[0] < prev_last:
                inversions += 1
            prev_last = values[-1]

        paid = pd.to_numeric(chunk["Amount Paid"], errors="coerce")
        received = pd.to_numeric(chunk["Amount Received"], errors="coerce")
        nonfinite += int((~np.isfinite(paid) | ~np.isfinite(received)).sum())
        nonpos += int(((paid <= 0) | (received <= 0)).sum())

        for column in ("From Bank", "To Bank"):
            bad_bank += int((~chunk[column].fillna("").str.match(BANK_RE)).sum())
        for column in ("Account", "Account.1"):
            bad_account += int((~chunk[column].fillna("").str.match(ACCOUNT_RE)).sum())
        bad_label += int((~chunk["Is Laundering"].isin(["0", "1"])).sum())
        unknown_fmt.update(chunk.loc[~chunk["Payment Format"].isin(KNOWN_FORMATS), "Payment Format"].tolist())
        for column in ("Receiving Currency", "Payment Currency"):
            unknown_cur.update(chunk.loc[~chunk[column].isin(KNOWN_CURRENCIES), column].tolist())

        same = chunk["Receiving Currency"] == chunk["Payment Currency"]
        same_cur_mismatch += int((same & ~np.isclose(paid, received, rtol=1e-9, atol=0.005)).sum())
        self_transfer += int(((chunk["From Bank"] == chunk["To Bank"])
                              & (chunk["Account"] == chunk["Account.1"])).sum())
        day = ts.dt.date.astype(str)
        day_rows.update(day.value_counts().to_dict())
        day_pos.update(day[chunk["Is Laundering"] == "1"].value_counts().to_dict())

    all_hashes = np.concatenate(hashes) if hashes else np.empty(0, np.uint64)
    _, counts = np.unique(all_hashes, return_counts=True)
    duplicates = int((counts - 1).sum())
    median_day = float(np.median(list(day_rows.values()))) if day_rows else 0.0
    tail_days = sorted(d for d, v in day_rows.items() if d != "NaT" and v < TAIL_DAY_SHARE * median_day)
    tail_rows = sum(day_rows[d] for d in tail_days)
    tail_pos = sum(day_pos.get(d, 0) for d in tail_days)

    def status(bad: int, warn: bool = False) -> str:
        return "PASS" if bad == 0 else ("WARN" if warn else "FAIL")

    report.update({
        "rows": n, "timestamp_min": str(ts_min), "timestamp_max": str(ts_max),
        "rows_per_day": dict(sorted(day_rows.items())), "positives_per_day": dict(sorted(day_pos.items())),
        "seconds": round(time.monotonic() - started, 1),
        "checks": {
            "schema": check("PASS", 11, "11 cột đúng thứ tự AMLWorld"),
            "missing_values": check(status(sum(missing.values())), dict(missing)),
            "transaction_id": check("INFO", None, "Dữ liệu gốc KHÔNG có mã giao dịch — không kiểm được trùng ID"),
            "duplicate_rows": check(status(duplicates, warn=True), duplicates,
                                    "Dòng trùng hoàn toàn (thừa). Không xóa: không phân biệt được với 2 giao "
                                    "dịch giống hệt trong cùng phút"),
            "invalid_timestamps": check(status(bad_ts), bad_ts, f"định dạng {TS_FORMAT}"),
            "invalid_amounts": check(status(nonpos + nonfinite), {"non_positive": nonpos, "non_finite": nonfinite}),
            "invalid_bank_ids": check(status(bad_bank), bad_bank, "mã ngân hàng phải là chữ số"),
            "invalid_account_ids": check(status(bad_account), bad_account, "số tài khoản phải là hex in hoa"),
            "invalid_labels": check(status(bad_label), bad_label, "Is Laundering ∈ {0, 1}"),
            "unknown_payment_formats": check(status(sum(unknown_fmt.values())), dict(unknown_fmt)),
            "unknown_currencies": check(status(sum(unknown_cur.values())), dict(unknown_cur)),
            "same_currency_amount_mismatch": check(status(same_cur_mismatch, warn=True), same_cur_mismatch,
                                                   "cùng loại tiền nhưng số nhận ≠ số trả"),
            "self_transfers": check("INFO", self_transfer, "người gửi = người nhận; giữ lại (cạnh tự vòng)"),
            "chronological_inversions": check(status(inversions, warn=True), inversions,
                                              "số lần thời điểm giảm so với dòng trước trong file"),
            "tail_days": check("WARN" if tail_days else "PASS",
                               {"days": tail_days, "rows": tail_rows, "positives": tail_pos},
                               f"ngày có < {TAIL_DAY_SHARE:.0%} lưu lượng ngày trung vị"),
        },
    })
    logger.info("Kiểm tra %s: %d dòng trong %.0f s", path.name, n, report["seconds"])
    return report


def validate_processed(processed_dir: str | Path, raw: dict | None = None, source: str = "amlworld") -> dict:
    """Kiểm các split đã xử lý và kho đặc trưng kịch bản; đối chiếu với báo cáo file gốc nếu có."""
    import pyarrow.parquet as pq

    from src.data.scenarios import REGISTRY
    from src.data.scenarios.store import part_path

    processed_dir = Path(processed_dir)
    splits = {}
    for split in ("train", "val", "test", "drift"):
        path = processed_dir / f"{source}_{split}.parquet"
        if not path.exists():
            continue
        table = pq.read_table(path, columns=["timestamp", "label", "eval_universe"]).to_pandas()
        y = table["label"].fillna(False).astype(bool)
        universe = table["eval_universe"].fillna(True).astype(bool)
        splits[split] = {"rows": len(table), "positives": int(y.sum()),
                         "positives_outside_universe": int((y & ~universe).sum()),
                         "time_min": table["timestamp"].min(), "time_max": table["timestamp"].max()}
    checks = {}
    order = [s for s in ("train", "val", "test") if s in splits]
    overlaps = []
    for a, b in zip(order, order[1:]):
        if splits[a]["time_max"] > splits[b]["time_min"]:
            overlaps.append(f"{a} > {b}")
    shared = [f"{a}/{b}" for a, b in zip(order, order[1:]) if splits[a]["time_max"] == splits[b]["time_min"]]
    checks["split_time_order"] = check("FAIL" if overlaps else ("WARN" if shared else "PASS"),
                                       {"overlaps": overlaps, "shared_boundary_minute": shared},
                                       "split sau phải không sớm hơn split trước; phút biên có thể dùng chung")
    outside = sum(v["positives_outside_universe"] for v in splits.values())
    checks["positives_in_universe"] = check("PASS" if outside == 0 else "WARN", outside,
                                            "nhãn dương nằm ngoài vũ trụ chấm điểm")
    if raw is not None:
        rows = sum(v["rows"] for v in splits.values())
        pos = sum(v["positives"] for v in splits.values())
        raw_pos = sum(raw.get("positives_per_day", {}).values())
        ok = rows == raw["rows"] and pos == raw_pos
        checks["reconcile_with_raw"] = check("PASS" if ok else "FAIL",
                                             {"processed_rows": rows, "raw_rows": raw["rows"],
                                              "processed_positives": pos, "raw_positives": raw_pos},
                                             "train + val + test + drift phải khớp file gốc")
    misaligned = []
    store_modules = []
    for name, module in REGISTRY.items():
        if not module.FEATURES or not part_path(processed_dir, name, "train").exists():
            continue
        store_modules.append(name)
        for split, info in splits.items():
            path = part_path(processed_dir, name, split)
            if not path.exists():
                misaligned.append(f"{name}.{split}: thiếu")
            elif pq.ParquetFile(path).metadata.num_rows != info["rows"]:
                misaligned.append(f"{name}.{split}: {pq.ParquetFile(path).metadata.num_rows} ≠ {info['rows']}")
    checks["feature_store_alignment"] = check("PASS" if not misaligned else "FAIL",
                                              {"modules": store_modules, "problems": misaligned},
                                              "mỗi file đặc trưng phải thẳng hàng theo dòng với split")
    return {"processed_dir": str(processed_dir),
            "splits": {k: {**v, "time_min": str(v["time_min"]), "time_max": str(v["time_max"])}
                       for k, v in splits.items()},
            "checks": checks}


def to_markdown(title: str, raw: dict | None, processed: dict | None) -> str:
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "INFO": "ℹ️"}
    lines = [f"## {title}", ""]
    for name, report in (("File gốc", raw), ("Dữ liệu đã xử lý", processed)):
        if not report:
            continue
        lines.append(f"### {name}")
        if name == "File gốc":
            lines.append(f"`{report['file']}` · {report.get('rows', 0):,} dòng · "
                         f"{report.get('timestamp_min')} → {report.get('timestamp_max')} · {report.get('seconds')} s")
        else:
            lines.append("| Split | Dòng | Nhãn dương | Từ | Đến |\n|---|---|---|---|---|")
            for split, info in report["splits"].items():
                lines.append(f"| {split} | {info['rows']:,} | {info['positives']:,} | {info['time_min']} | "
                             f"{info['time_max']} |")
        lines += ["", "| Kiểm tra | Kết quả | Giá trị | Ghi chú |", "|---|---|---|---|"]
        for check_name, c in report["checks"].items():
            value = c["value"] if not isinstance(c["value"], dict) or len(str(c["value"])) < 160 else "(xem JSON)"
            lines.append(f"| {check_name} | {icon.get(c['status'], '')} {c['status']} | {value} | {c['detail']} |")
        lines.append("")
    return "\n".join(lines)
