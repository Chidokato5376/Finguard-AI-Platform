# Phase 8 — Kiểm định tổng thể (số liệu gốc)

Tài liệu tổng hợp nằm ở [`docs/fa2/`](../../docs/fa2/): Final Report, Model Evaluation, Limitations, Demo Guide, Architecture, Technical Documentation, Workflow Documentation.

| Tệp | Nội dung | Dữ liệu | Lệnh |
|---|---|---|---|
| `test_protocol.md`, `test_protocol.sha256` | Giao thức đánh giá test, đăng ký trước (commit `70f1300`) | — | `phase8_validation.py freeze` |
| `TEST_RUN.lock` | Thời điểm chạy, SHA-256 giao thức và kết quả — chặn chạy lại | — | — |
| `test_runs.csv` | 30 lượt (6 mô hình × 5 seed): AUPRC, ROC, P / R@K, ma trận nhầm lẫn ở 🔴 / 🟡, ngưỡng, µs / GD | AMLWorld test (có nhãn) | `phase8_validation.py test --confirm …` |
| `test_summary_5seeds.csv` | Trung bình / độ lệch chuẩn / min / max theo mô hình | AMLWorld test | (như trên) |
| `test_results.json` | KTC bootstrap: M2s − M0s / M0 / base18s; KTC AUPRC M2s | AMLWorld test | (như trên) |
| `test_typology.csv`, `test_case_level.csv` | Recall theo kiểu hình; recall theo vụ (kiểu, phạm vi, kích thước) | AMLWorld test | (như trên) |
| `multi_seed_val_runs.csv`, `multi_seed_val_summary.csv` | 5 seed trên val-báo-cáo, gồm M0s ⊕ DRRE R7 | AMLWorld val | `phase8_validation.py seeds`, `seed_report` |
| `robustness_simulated_runs.csv`, `robustness_simulated_summary.csv` | Độ bền engine mạng lưới theo 5 tham số, 10 lần lặp | **MÔ PHỎNG** | `phase8_robustness.py` |
| `e2e_run.json` | Quy trình đầu-cuối 14 bước | **MÔ PHỎNG** | `phase8_e2e.py` |
| `performance.json` | Thời gian xử lý dữ liệu, suy luận, đồ thị, hồ sơ, báo cáo, tải trang | AMLWorld val + mô phỏng | `phase8_performance.py` |

`scores/` (điểm val của seed 1–4) và `models/fa2_phase8/` không đưa lên git.
