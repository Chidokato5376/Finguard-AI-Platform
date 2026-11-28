"""FA 2.0 Phase 2 — kiểm tra chất lượng dữ liệu: mỗi loại lỗi cài sẵn phải bị bắt đúng số lượng."""

from __future__ import annotations

import pandas as pd

from src.data.validation import to_markdown, validate_processed, validate_raw_csv

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering\n")
GOOD = "2022/09/01 00:{m:02d},010,8000EBD30,011,800A1B2C0,100.00,US Dollar,100.00,US Dollar,ACH,0\n"


def _write(tmp_path, rows: list[str]):
    path = tmp_path / "X_Trans.csv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


def test_file_sach_qua_moi_phep_kiem(tmp_path):
    report = validate_raw_csv(_write(tmp_path, [GOOD.format(m=m) for m in range(10)]))
    assert report["rows"] == 10
    failed = {k: c for k, c in report["checks"].items() if c["status"] in ("FAIL", "WARN")}
    assert failed == {}


def test_bat_dung_tung_loi(tmp_path):
    rows = [GOOD.format(m=m) for m in range(5)]
    rows.append(GOOD.format(m=5))
    rows.append(GOOD.format(m=5))                                                      # trùng hoàn toàn dòng trên
    rows.append("2022/13/01 00:07,010,8000EBD30,011,800A1B2C0,1,US Dollar,1,US Dollar,ACH,0\n")   # tháng 13
    rows.append("2022/09/01 00:08,010,8000EBD30,011,800A1B2C0,0,US Dollar,0,US Dollar,ACH,0\n")   # số tiền 0
    rows.append("2022/09/01 00:09,01A,8000EBD30,011,zzz,5,US Dollar,5,US Dollar,ACH,2\n")          # bank, account, nhãn
    rows.append("2022/09/01 00:01,010,8000EBD30,011,800A1B2C0,9,US Dollar,7,US Dollar,Barter,0\n")  # lùi giờ, lệch tiền, kênh lạ
    rows.append("2022/09/01 00:11,010,8000EBD30,010,8000EBD30,5,Dogecoin,5,US Dollar,ACH,0\n")      # tự chuyển, tiền lạ
    c = validate_raw_csv(_write(tmp_path, rows))["checks"]
    assert c["duplicate_rows"]["value"] == 1 and c["duplicate_rows"]["status"] == "WARN"
    assert c["invalid_timestamps"]["value"] == 1
    assert c["invalid_amounts"]["value"]["non_positive"] == 1
    assert c["invalid_bank_ids"]["value"] == 1 and c["invalid_account_ids"]["value"] == 1
    assert c["invalid_labels"]["value"] == 1
    assert c["unknown_payment_formats"]["value"] == {"Barter": 1}
    assert c["unknown_currencies"]["value"] == {"Dogecoin": 1}
    assert c["same_currency_amount_mismatch"]["value"] == 1
    assert c["self_transfers"]["value"] == 1
    assert c["chronological_inversions"]["value"] >= 1


def test_sai_luoc_do_dung_ngay(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert validate_raw_csv(path)["checks"]["schema"]["status"] == "FAIL"


def _split(path, start, n, positives, universe=True):
    pd.DataFrame({
        "timestamp": pd.date_range(start, periods=n, freq="min"),
        "label": [True] * positives + [False] * (n - positives),
        "eval_universe": [universe] * n,
    }).to_parquet(path)


def test_doi_chieu_split_voi_file_goc(tmp_path):
    _split(tmp_path / "amlworld_train.parquet", "2022-09-01 00:00", 6, 1)
    _split(tmp_path / "amlworld_val.parquet", "2022-09-01 00:05", 2, 0)   # phút biên dùng chung
    _split(tmp_path / "amlworld_test.parquet", "2022-09-01 00:07", 2, 1)
    raw = {"rows": 10, "positives_per_day": {"2022-09-01": 2}}
    report = validate_processed(tmp_path, raw)
    assert report["checks"]["reconcile_with_raw"]["status"] == "PASS"
    assert report["checks"]["split_time_order"]["status"] == "WARN"
    assert report["checks"]["positives_in_universe"]["status"] == "PASS"
    assert "| train |" in to_markdown("X", None, report)

    raw_bad = {"rows": 11, "positives_per_day": {"2022-09-01": 2}}
    assert validate_processed(tmp_path, raw_bad)["checks"]["reconcile_with_raw"]["status"] == "FAIL"
