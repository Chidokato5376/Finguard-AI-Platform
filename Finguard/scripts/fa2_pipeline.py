"""FA 2.0 Phase 2 — Data & Feature Pipeline (chạy được lại, không ghi đè dữ liệu gốc).

    Raw CSV ─► Data Validation ─► Cleaning / Historical processing ─► Feature Engineering ─► Feature table
    (chỉ đọc)  (báo cáo JSON+MD)   (data/processed_*/, đã có từ       (scenarios/ rfd_*.parquet,   (manifest JSON:
                                    src/data/preprocessing.py)         cửa sổ từ config)            định danh, cột, cửa sổ)

Tầng dữ liệu được tách riêng: CSV gốc (thư mục cha, không bao giờ ghi) · split đã làm sạch
`data/processed_*/amlworld_{train,val,test,drift}.parquet` · đặc trưng `data/processed_*/scenarios/`
· bảng đầu vào mô hình được ghép khi đọc bằng `src.data.scenarios.store.read_split` (thẳng hàng
theo dòng). Bước dựng đặc trưng gọi lại scripts/build_scenarios.py nên mô-đun đã tính rồi (cùng
VERSION, dữ liệu, tỷ giá) được bỏ qua.

    python -X utf8 scripts/fa2_pipeline.py --dataset HI-Small
    python -X utf8 scripts/fa2_pipeline.py --dataset HI-Medium --keep-awake
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.data.scenarios import REGISTRY, RFD_MODULES  # noqa: E402
from src.data.validation import to_markdown, validate_processed, validate_raw_csv  # noqa: E402

DATASETS = {"HI-Small": "processed_aml_v2", "HI-Medium": "processed_hi_medium",
            "LI-Small": "processed_li_small", "LI-Medium": "processed_li_medium"}
OUT = ROOT / "reports" / "phase_02_feature_engineering"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--raw-dir", default=str(ROOT.parents[1]), help="thư mục chứa *_Trans.csv gốc")
    parser.add_argument("--modules", default=",".join(RFD_MODULES + ("base_strict",)))
    parser.add_argument("--skip-raw", action="store_true", help="dùng lại báo cáo file gốc đã có")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--keep-awake", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "logs" / f"fa2_pipeline_{args.dataset}.log"
    log_path.parent.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")])
    log = logging.getLogger("fa2")
    t0 = time.monotonic()
    raw_csv = Path(args.raw_dir) / f"{args.dataset}_Trans.csv"
    processed = ROOT / "data" / DATASETS[args.dataset]
    stem = args.dataset.lower().replace("-", "_")
    raw_json = OUT / f"data_quality_{stem}_raw.json"

    # 1. Kiểm tra file gốc (chỉ đọc)
    if args.skip_raw and raw_json.exists():
        raw = json.loads(raw_json.read_text(encoding="utf-8"))
        log.info("Dùng lại báo cáo file gốc: %s", raw_json.name)
    else:
        log.info("[1/4] Kiểm tra file gốc %s", raw_csv)
        raw = validate_raw_csv(raw_csv)
        raw_json.write_text(json.dumps(raw, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # 2. Kiểm tra split đã xử lý + đối chiếu với file gốc
    log.info("[2/4] Kiểm tra dữ liệu đã xử lý %s", processed)
    before = validate_processed(processed, raw)

    # 3. Dựng đặc trưng (không đụng parquet split, chỉ ghi file mới trong scenarios/)
    modules = [m.strip() for m in args.modules.split(",") if m.strip()]
    if not args.skip_build:
        log.info("[3/4] Dựng đặc trưng: %s", modules)
        cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "build_scenarios.py"),
               "--processed-dir", str(processed), "--raw-csv", str(raw_csv), "--scenarios", ",".join(modules)]
        if args.keep_awake:
            cmd.append("--keep-awake")
        subprocess.run(cmd, check=True, cwd=ROOT)

    # 4. Kiểm tra lại kho đặc trưng và ghi manifest bảng đặc trưng
    log.info("[4/4] Kiểm tra kho đặc trưng và ghi manifest")
    after = validate_processed(processed, raw)
    store = processed / "scenarios"
    manifest = {
        "dataset": args.dataset, "processed_dir": str(processed.relative_to(ROOT)), "git_commit": git_commit(),
        "config": {"path": "config/fa2_features.yaml", "sha256_16": sha(ROOT / "config" / "fa2_features.yaml")},
        "modules": {m: {"version": REGISTRY[m].VERSION, "features": REGISTRY[m].FEATURES,
                        "meta": json.loads((store / f"{m}.meta.json").read_text(encoding="utf-8"))
                        if (store / f"{m}.meta.json").exists() else None} for m in modules},
        "splits": after["splits"], "seconds": round(time.monotonic() - t0, 1),
    }
    (OUT / f"feature_table_manifest_{stem}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / f"data_quality_{stem}.json").write_text(
        json.dumps({"raw": raw, "processed": after}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / f"data_quality_{stem}.md").write_text(
        to_markdown(f"Chất lượng dữ liệu — {args.dataset}", raw, after), encoding="utf-8")
    bad = [k for r in (raw, before, after) for k, c in r["checks"].items() if c["status"] == "FAIL"]
    log.info("Xong %s trong %.0f s. FAIL: %s", args.dataset, time.monotonic() - t0, bad or "không có")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
