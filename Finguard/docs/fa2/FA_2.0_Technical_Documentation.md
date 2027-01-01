# FinGuard AI 2.0 — Tài liệu kỹ thuật

## 1. Môi trường

- **Python 3.10** (`D:\…\.venv`), ghim phiên bản trong `Finguard/requirements.txt` và `Finguard/constraints.txt`.
  - `numpy<2` (torch 2.2), scikit-learn 1.4.2 (khớp mô hình đã lưu), streamlit 1.65.0, shap 0.49.1.
  - Thêm cho phần báo cáo: python-docx 1.1.2, fpdf2 2.8.1.
- **Web:** `Finguard/prototype/requirements.txt` gọn hơn (torch CPU cho Linux; không có qiskit, nên QAOA tự bỏ qua).
- **Máy của nhóm:** i7-13620H, 31,6 GB RAM, không GPU. Máy chậm khoảng 4 lần khi chạy pin; mọi phép đo dài đều chạy khi cắm sạc.

## 2. Cấu trúc mã

| Thư mục | Nội dung |
|---|---|
| `src/data/` | `loaders.py` (AMLWorld → lược đồ chung, `B<ngân hàng>_<tài khoản>`), `validation.py` (kiểm tra CSV gốc & dữ liệu đã xử lý), `preprocessing.py` (chia theo thời gian, tách ngày chèn muộn, vũ trụ chấm điểm), `features.py` (đặc trưng gốc) |
| `src/data/scenarios/` | 17 mô-đun đặc trưng; mỗi mô-đun có `NAME`, `VERSION`, `FEATURES`, `compute(Stream)`. `Stream` không chứa nhãn. `store.py` đọc / ghép cột theo split |
| `src/drre/` | DRRE v1 / v2 (bộ nhớ hành vi GRU + đồ thị quá khứ BiEdge), `train.py` (resume, keep-awake) |
| `src/network/` | `graph.py` (TemporalGraph CSR), `detect.py` (5 bộ phát hiện, mã ổn định SHA-1), `scoring.py` (chỉ báo rủi ro mạng lưới noisy-OR) |
| `src/cases/` | `db.py` (lược đồ, trigger chỉ ghi thêm), `service.py` (CaseService: RBAC, máy trạng thái, nhiều mắt, gộp / tách) |
| `src/reporting/` | `builder.py` (11 nhóm, đánh dấu thiếu), `service.py` (STRService: phiên bản, vòng duyệt, 10 kiểm tra), `export.py` (DOCX / PDF / PNG / ZIP) |
| `src/qape/` | `qubo.py`, `solvers.py` (Greedy, ILP, SA, QAOA theo cảnh báo); `case_allocation.py` (6 phương pháp theo hồ sơ + cận LP) |
| `src/simulation/` | `patterns.py`: giao dịch **MÔ PHỎNG** (nền, gom-tỏa, chuỗi nhiều tầng), xuất CSV định dạng IBM |
| `prototype/` | Web Streamlit: `app.py`, `core.py` (nạp gói, chấm điểm), `inference.py` (kiểm tra đầu vào, SHAP), `investigation.py`, `cases.py` (lớp nối dịch vụ), `str_ui.py`, `views/` (15 trang), `bundle/` |
| `scripts/` | Pipeline và thí nghiệm theo phase (`fa2_pipeline.py`, `phase3_benchmark.py`, `phase4_network.py`, `phase7_qape_cases.py`, `phase8_*.py`, …) |
| `config/` | `config.yaml`, `fa2_features.yaml`, `fa2_network.yaml`, `fa2_case_workflow.yaml`, `fa2_str_reporting.yaml`, `fa2_qape_cases.yaml` |
| `tests/` | pytest, 36 tệp |

## 3. Lệnh tái lập (chạy trong `Finguard/`)

| Việc | Lệnh | Thời gian (cắm sạc) |
|---|---|---|
| Tiền xử lý HI-Medium | `python -m src.data.preprocessing --source amlworld --raw-path ../../HI-Medium_Trans.csv --patterns-path ../../HI-Medium_Patterns.txt --min-daily-volume 100000 --output data/processed_hi_medium` | ~12 phút |
| Kiểm tra dữ liệu + đặc trưng FA 2.0 | `python -X utf8 scripts/fa2_pipeline.py --dataset HI-Medium --keep-awake` | ~9 phút (17 mô-đun) |
| Đặc trưng của mô hình web (M2s) | `python -X utf8 scripts/build_scenarios.py --processed-dir data/processed_hi_medium --raw-csv ../../HI-Medium_Trans.csv --scenarios mule_chain,cross_bank_fx,cycle,base_strict,rfd_fan_in,rfd_fan_out,rfd_intermediary` | vài phút |
| Học lại riêng mô hình web (M2s) | `python -X utf8 scripts/phase3_benchmark.py fit --dataset HI-Medium --only G_M2s` | ~4 phút |
| Học & chấm GBDT Phase 3 | `python -X utf8 scripts/phase3_benchmark.py fit --dataset HI-Medium` rồi `eval` | ~3 phút / mô hình |
| Engine mạng lưới | `python -X utf8 scripts/phase4_network.py …` | ~1 phút (val) |
| Nhiều seed (Phase 8) | `python -X utf8 scripts/phase8_validation.py seeds --seeds 1,2,3,4` rồi `seed_report` | ~75 phút |
| Tập test (một lần) | `python -X utf8 scripts/phase8_validation.py test --confirm TOI-DONG-Y-CHAY-TEST-MOT-LAN` | xem báo cáo |
| Đầu-cuối / độ bền / hiệu năng | `scripts/phase8_e2e.py`, `phase8_robustness.py`, `phase8_performance.py` | vài giây – vài phút |
| Benchmark QAPE theo hồ sơ | `python -X utf8 scripts/phase7_qape_cases.py` | ~8 phút |
| Kiểm thử | `python -m pytest tests -q` | ~1,5 phút |
| Web | `streamlit run prototype/app.py` | — |

## 4. Mô hình

| Mô hình | Cột | Ghi chú |
|---|---|---|
| **M0** (web cũ, đến 29/11/2026) | 28: 18 gốc + 10 kịch bản | HistGradientBoosting 200 vòng, `class_weight=balanced`, seed 42. **Có rò rỉ** thứ tự dòng cùng phút (Phase 2) |
| **M2s** (được chọn ở Phase 3, **đang chạy trên web**) | 42: 18 gốc strict + 10 kịch bản + 14 mạng lưới (FAN-IN 5, FAN-OUT 6, Intermediary 3) | Cùng siêu tham số; không có rò rỉ đã biết |
| DRRE R7 | 28 cột (bản có rò rỉ) | Học sâu; nghiên cứu, không còn trong điểm web, không đưa vào đánh giá test |
| Hệ thống web | Phân vị điểm GBDT M2s trên toàn val | Hiệu chỉnh isotonic; ngưỡng chọn trên val-chọn: 🔴 top 0,075%, 🟡 top 0,311% |

## 5. Lưu trữ

- `data/processed_*` (parquet theo split) và `data/processed_*/scenarios/<mô-đun>.<split>.parquet`. Không đưa lên git.
- `models/` (joblib, checkpoint DRRE). Không đưa lên git, trừ `prototype/bundle/models`.
- `prototype/data/cases.sqlite`: hồ sơ, báo cáo, nhật ký. Không đưa lên git (có test kiểm).
- `reports/**/scores/`: điểm số trung gian. Không đưa lên git.

## 6. Kiểm thử

| Nhóm | Tệp |
|---|---|
| Dữ liệu & đặc trưng | `test_amlworld_loader.py`, `test_data_schema.py`, `test_validation.py`, `test_features.py`, `test_scenarios.py`, `test_rfd_features.py`, `test_graph_features.py` |
| Mô hình & chấm điểm | `test_drre_train.py`, `test_drre_v2.py`, `test_past_graph.py`, `test_2c.py`, `test_stateful_scoring.py`, `test_scoring_service.py`, `test_leaderboard.py`, `test_explainability.py` |
| Mạng lưới | `test_network_engine.py` |
| Hồ sơ | `test_case_service.py` (18) |
| STR | `test_str_reporting.py` (17) |
| QAPE | `test_qape*.py`, `test_qape_cases.py` (11) |
| Giao diện | `test_investigation.py` (AppTest) |
| Phase 8 | `test_e2e_workflow.py` (2), `test_security_access.py` (9) |

Tổng số test: xem `FA_2.0_Final_Report.md`.

## 7. Quy ước

- **Không đọc nhãn** trong mô-đun đặc trưng (`Stream` không có nhãn).
- **Chọn trên val-chọn, báo cáo trên val-báo-cáo:** val chia đôi theo thời gian. Tập test chỉ dùng theo `test_protocol.md`.
- **Đổi công thức đặc trưng** thì tăng `VERSION` để tính lại.
- **Mọi ngưỡng / tham số nghiệp vụ** nằm trong YAML.
- **Không ghi đồng tác giả** công cụ AI trong commit (quy ước của nhóm).
