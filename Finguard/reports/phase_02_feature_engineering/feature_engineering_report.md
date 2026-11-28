# Feature Engineering Report — FA 2.0 Phase 2

*28/11/2026 · Không huấn luyện lại mô hình đang chạy, không đọc tập test, không sửa dữ liệu gốc hay split đã xử lý.*

## Tóm tắt

1. **Pipeline dữ liệu & đặc trưng chạy được lại** trên HI-Small (61 s) và HI-Medium (~12 phút lần đầu); không phép kiểm chất lượng nào FAIL; số dòng và số nhãn khớp tuyệt đối với file gốc.
2. **21 đặc trưng Rapid Fund Dispersion** (FAN-IN 5, FAN-OUT 6, chuyển tiếp 7, trung gian 3), cửa sổ cấu hình được, đúng thời điểm, có test.
3. **Phát hiện rò rỉ do thứ tự dòng cùng phút** ở 14 đặc trưng gốc: đảo thứ tự trong phút đổi giá trị của 54% dòng rửa tiền và làm AUPRC GBDT 18 cột rơi 0,477 → 0,228 (HI-Small). Đã viết bản nghiêm ngặt `base_strict`.
4. **So sánh sơ bộ (val-chọn)**: thêm RFD tăng **+0,012 [+0,002; +0,024]** AUPRC trên HI-Medium (0,612 → 0,624), **+0,015** trên nền nghiêm ngặt (0,558 → 0,573); không có lợi trên HI-Small (chuỗi thời gian quá ngắn so với cửa sổ 7 ngày). Nhóm chuyển tiếp & trung gian gần như không có tín hiệu ở cấp giao dịch → để dành cho Network Engine (Phase 4).

## Tiêu chí nghiệm thu

| Tiêu chí | Kết quả |
|---|---|
| Pipeline chạy được trên dữ liệu đã xác nhận | ✅ HI-Small, HI-Medium (`scripts/fa2_pipeline.py`) |
| Không làm thay đổi raw data | ✅ CSV chỉ đọc; split đã xử lý chỉ đọc; chỉ thêm file mới trong `scenarios/` |
| Mọi đặc trưng có công thức và định nghĩa | ✅ `feature_dictionary.csv` (35 cột mới + 3 đặc trưng không triển khai kèm lý do) |
| Không có feature leakage đã biết | ✅ cho mọi cột mới (test nhân quả + thứ tự). ⚠ Rò rỉ thứ tự ở 14 cột gốc **đang dùng** đã được phát hiện, đo và có bản thay thế; việc thay trong mô hình chính thuộc Phase 3 |
| Có unit tests | ✅ 437/437 test toàn repo đạt (35 test mới) |
| Tái tạo được trên cùng dữ liệu | ✅ tất định; manifest ghi commit, sha cấu hình, VERSION, dấu vân tay dữ liệu & tỷ giá |

## 1. Kiến trúc pipeline (Task 1)

```
Raw CSV (chỉ đọc)
  └─► [1] Data Validation ── src/data/validation.validate_raw_csv  → data_quality_<bộ>_raw.json
  └─► [2] Cleaning + Historical processing ── src/data/preprocessing.run_pipeline (ĐÃ CÓ, không chạy lại)
          • ghép định danh ngân hàng_tài khoản, sắp ổn định theo thời gian
          • tách "ngày đuôi" sang split drift (không xóa)
          • chia 70/15/15 theo thời gian; mã hóa danh mục học trên train
          • KHÔNG xóa dòng trùng (không có mã giao dịch để phân biệt)
      ► validate_processed: đối chiếu số dòng & số nhãn với file gốc, thứ tự split, vũ trụ chấm điểm
  └─► [3] Feature Engineering ── scripts/build_scenarios.py + src/data/scenarios/<mô-đun>.py
          • Stream: luồng giao dịch đã mã hóa, KHÔNG chứa nhãn
          • mỗi mô-đun ghi data/processed_*/scenarios/<mô-đun>.<split>.parquet + .meta.json
  └─► [4] Feature table ── manifest feature_table_manifest_<bộ>.json (commit, cấu hình, VERSION, dấu vân tay)
  └─► Model input ── src/data/scenarios/store.read_split(split, cột) ghép theo dòng khi đọc
```

Chạy toàn bộ: `python -X utf8 scripts/fa2_pipeline.py --dataset HI-Small` (hoặc `HI-Medium --keep-awake`). Log ghi ở `logs/fa2_pipeline_<bộ>.log`.

| Tầng | Nơi lưu | Ghi đè? |
|---|---|---|
| Raw | `D:\Risk Management - HVTC Competition\*_Trans.csv` | Không bao giờ |
| Cleaned + processed | `data/processed_*/amlworld_{train,val,test,drift}.parquet` | Không (Phase 2 chỉ đọc) |
| Engineered features | `data/processed_*/scenarios/*.parquet` | Chỉ thêm file mới cho mô-đun mới |
| Model-ready | ghép trong bộ nhớ bằng `read_split` | — |
| Báo cáo | `reports/phase_02_feature_engineering/` | — |

## 2. Kiểm tra dữ liệu (Task 2)

`src/data/validation.py` — 15 phép kiểm file gốc + 4 phép kiểm dữ liệu đã xử lý; mỗi phép trả về PASS / WARN / FAIL / INFO. Kết quả lần chạy 28/11/2026 ở `data_quality_report.md`. Không phép kiểm nào FAIL trên HI-Small và HI-Medium.

## 3. Đặc trưng Rapid Fund Dispersion (Task 3)

Chi tiết công thức, ý nghĩa, trường gốc, cửa sổ, xử lý thiếu, rủi ro rò rỉ, đường dẫn mã và test của từng cột: `feature_dictionary.csv`.

| Nhóm | Mô-đun | Số cột | Đã triển khai | Không triển khai (lý do) |
|---|---|---|---|---|
| A. Fund collection / FAN-IN | `rfd_fan_in` | 5 | unique senders, incoming count, incoming amount, source diversity, tập trung theo thời gian | Herfindahl theo nguồn — chi phí O(Σ cửa sổ) |
| B. Rapid transfer | `rfd_rapid_transfer` | 7 | holding time (đầu & cuối), out/in ratio, số khoản ra sau khoản vào cuối, amount similarity (với mức vào trung bình), nguồn & tiền vào | Khớp số tiền tốt nhất với MỌI khoản vào — cần truy vấn cực trị theo khoảng (~6 GB với HI-Medium) |
| C. Fund dispersion / FAN-OUT | `rfd_fan_out` | 6 | unique receivers, outgoing count, outgoing amount, destination diversity, độ đều số tiền (chia nhỏ), tập trung theo thời gian | Đa dạng ngân hàng đích đã có (`cb_log_n_banks_7d`) |
| D. Intermediary network | `rfd_intermediary` | 3 | người nhận là trung gian, số khoản vào đến từ trung gian, độ sâu chuỗi (≤ 4 tầng) | Kích thước mạng, số đường đi, số tầng của cả mạng — đại lượng cấp mạng con → Phase 4 |
| Task 4 (sửa rò rỉ thứ tự) | `base_strict` | 14 | 14 đặc trưng gốc tính lại chỉ từ giao dịch có thời điểm < t, theo USD | — |

Cửa sổ cấu hình ở `config/fa2_features.yaml` (mặc định W = 168 giờ, R = 24 giờ, độ sâu tối đa 4); biến môi trường `FINGUARD_FA2_CONFIG` trỏ sang file khác. Cửa sổ đi vào `VERSION` của mô-đun nên đổi cấu hình là tự tính lại, không dùng nhầm kho cũ.

## 4. Đúng thời điểm (Task 4)

Xem `leakage_audit.md`. Tóm tắt: mọi mô-đun mới dùng cửa sổ nửa mở `[t − W, t)` loại cả dòng cùng phút, có test nhân quả và test không phụ thuộc thứ tự. Phát hiện quan trọng: 14 đặc trưng gốc hiện tại phụ thuộc thứ tự dòng cùng phút (54% dòng rửa tiền đổi giá trị khi đảo thứ tự; AUPRC GBDT 18 cột rơi 0,477 → 0,228) → đã viết `base_strict`.

## 5. Triển khai (Task 5)

| Yêu cầu | Đáp ứng |
|---|---|
| Không phụ thuộc notebook | Toàn bộ logic trong `src/data/validation.py`, `src/data/scenarios/rfd_*.py`, `base_strict.py`, `rfd_config.py`; script trong `scripts/fa2_*.py` |
| Chạy với HI-Small và HI-Medium | Đã chạy cả hai (bảng 6) |
| Cấu hình cửa sổ | `config/fa2_features.yaml` + kiểm tra giới hạn (≤ 192 giờ) |
| Logging | `logging` ra màn hình + `logs/fa2_pipeline_<bộ>.log` |
| Data validation | Bước 1, 2 và 4 của pipeline |
| Tái tạo kết quả | Tất định (không ngẫu nhiên); manifest ghi commit, sha cấu hình, VERSION, dấu vân tay dữ liệu & tỷ giá |
| Unit tests | `tests/test_rfd_features.py` (11), `tests/test_validation.py` (4), và 5 phép kiểm chung × 5 mô-đun mới trong `tests/test_scenarios.py` → **437/437 test toàn repo đạt** |

## 6. Hiệu năng đo được (28/11/2026, laptop 32 GB RAM)

| Bước | HI-Small (5,08 triệu dòng) | HI-Medium (31,9 triệu dòng) |
|---|---|---|
| Kiểm tra file gốc | 20 s | ~3 phút |
| Dựng Stream | 2 s | 30 s |
| `rfd_fan_in` | 11 s | 172 s |
| `rfd_fan_out` | 11 s | 140 s |
| `rfd_rapid_transfer` | 10 s | 104 s |
| `rfd_intermediary` | 4 s | 26 s |
| `base_strict` | 39 s | 435 s |
| Toàn pipeline (lần đầu) | 61 s | 741 s |

## 7. Kết quả so sánh

Xem `feature_comparison.md`.
