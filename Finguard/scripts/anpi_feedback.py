"""Giai đoạn 5: lấy vụ đã duyệt cho ANPI và cập nhật sổ theo dõi độ đúng.

    python -X utf8 scripts/anpi_feedback.py                                   # chỉ xem đang có bao nhiêu vụ dùng được
    python -X utf8 scripts/anpi_feedback.py --export <tệp.csv>                # ghi tệp cho anpi_forecast.py --confirmed
    python -X utf8 scripts/anpi_feedback.py --record confirm                  # thêm kết quả của một lát vào sổ

Tệp xuất chứa mã tài khoản của vụ thật, nên phải đặt NGOÀI repo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.forecast import feedback  # noqa: E402

REPORT = ROOT / "reports/anpi_integration"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", type=Path, default=Path(os.environ.get("FINGUARD_CASE_DB") or ROOT / "prototype/data/cases.sqlite"))
    ap.add_argument("--export", type=Path)
    ap.add_argument("--record", choices=("dev", "confirm"))
    a = ap.parse_args()
    d, demo = feedback.approved_accounts(a.db)
    print(f"Tài khoản thuộc vụ đã duyệt: {len(d)} (bỏ qua {demo} tài khoản của hồ sơ minh họa). "
          f"Cần ít nhất {feedback.MIN_CONFIRMED} để chấm riêng phần rửa tiền.")
    if a.export:
        if ROOT in a.export.resolve().parents:
            raise SystemExit("Tệp này chứa mã tài khoản của vụ thật: hãy đặt ngoài thư mục dự án.")
        d.to_csv(a.export, index=False, lineterminator="\n")
        print(f"Đã ghi {a.export}")
    if a.record:
        s = json.loads((REPORT / f"summary_{a.record}_as_of.json").read_text(encoding="utf-8"))
        t = feedback.merge_record(REPORT / "track_record.csv", feedback.track_record(s), a.record)
        print(f"Sổ theo dõi có {len(t)} dòng; ANPI kém cách đơn giản ở {int(t['anpi_behind'].sum())} dòng.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
