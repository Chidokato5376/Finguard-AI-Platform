# Giao thức đánh giá tập test — FA 2.0 Phase 8 (đặt TRƯỚC khi chạy)

*Viết và commit ngày 29/11/2026, trước khi đọc bất kỳ nhãn hay điểm nào của tập test. Script `scripts/phase8_validation.py test` kiểm SHA-256 của file này và từ chối chạy nếu file bị sửa sau khi chốt.*

## 1. Trạng thái tập test trước khi chạy

- Tập test HI-Medium (`data/processed_hi_medium/amlworld_test.parquet`) có **4.783.689 giao dịch**, thời gian 15/09/2022 01:24 – 16/09/2022 23:59. Đây là 15% cuối theo thời gian, đã tách khỏi các ngày «chèn muộn» (`drift`).
- **Chưa được dùng** để chọn mô hình, đặc trưng, ngưỡng, trọng số trộn hay checkpoint. Bằng chứng:
  - Phase 1 đã kiểm toán: `reports/phase_01_audit/evaluation_audit.md`, `phase_01_summary.md`.
  - Phase 3 chọn mô hình chỉ trên val-chọn: `reports/phase_03_detection/final_model_selection.md`.
- Đã làm trên tập test: **tính đặc trưng** (không dùng nhãn) ở Phase 2 bằng cùng mã với train và val. Không có lần chấm điểm hay đọc nhãn nào.

## 2. Mô hình đánh giá (đã chốt ở Phase 3 — không thêm, không bớt sau khi xem kết quả)

| Vai trò | Cấu hình | Mô tả |
|---|---|---|
| **Chính** | **M2s** (`G_M2s`, 42 cột) | GBDT strict + kịch bản + mạng lưới FAN-IN / FAN-OUT / Intermediary. Được chọn ở Phase 3 |
| Đối chứng | M0s (`G_M0s`, 28 cột) | Cùng mô hình, bỏ 14 cột mạng lưới |
| Đối chứng | M0 (`G_M0`, 28 cột) | Mô hình web hiện tại, **có** rò rỉ thứ tự dòng cùng phút. Báo cáo để biết mức chênh |
| Ablation | `G_base18s` (18), `G_M0s+RT` (34), `G_M4s` (48) | GBDT only / thêm Rapid Transfer / đầy đủ RFD |

- **Huấn luyện:** HistGradientBoosting 200 vòng, `class_weight=balanced`, không dừng sớm. Học trên train (vũ trụ chấm điểm) với **5 seed {42, 1, 2, 3, 4}**.
  - Seed 42 là mô hình của Phase 3; 4 seed còn lại học ở Phase 8 trên cùng train.
  - Mọi seed đều được báo cáo, **không chọn seed**.
- **Không đánh giá trên test:**
  - DRRE R7 và các cấu hình trộn DRRE (M3 / M4 / M3s / M4s). Lý do: DRRE R7 học trên cột có rò rỉ thứ tự (Phase 3), chỉ có một lần huấn luyện, và chấm nối trạng thái qua test tốn nhiều giờ.
  - Phần đóng góp của DRRE chỉ báo cáo trên val (Phase 3).

## 3. Ngưỡng (cố định từ val-chọn, không chỉnh trên test)

Với mỗi mô hình và mỗi seed, trên **val-chọn** (nửa đầu val theo thời gian):
- 🔴 **Chặn ngay** = điểm tại F1 tốt nhất;
- 🟡 **Cần xác minh** = điểm nhỏ nhất đạt recall 70%.

Áp nguyên **giá trị điểm** này lên test. Báo cáo thêm (thứ yếu) kết quả ở cùng **tỷ lệ cảnh báo** như trên val-chọn.

## 4. Chỉ số (trên vũ trụ chấm điểm của test; bỏ Wire / Reinvestment như mọi phase trước)

- PR-AUC (AUPRC), ROC-AUC.
- Precision@K, Recall@K với K ∈ {100, 500, 1000, 2000}.
- Tại 🔴 và 🟡: số cảnh báo, tỷ lệ cảnh báo, ma trận nhầm lẫn (TP / FP / FN / TN), precision, recall, F1, FPR.
- Thời gian chấm (µs / giao dịch).
- **Độ ổn định:** trung bình, độ lệch chuẩn, min, max qua 5 seed.
- **Khoảng tin cậy 95%:** bootstrap ghép cặp (200 vòng, seed 42) cho M2s − M0s và M2s − M0, tính trên seed 42.
- **Theo kiểu hình** (laundering_pattern) và **theo vụ:** một vụ (pattern trong `HI-Medium_Patterns.txt`) được coi là «bị phát hiện» khi có ≥ 1 giao dịch của nó ở mức 🟡 trở lên. Báo cáo theo kích thước vụ và theo phạm vi (trọn trong test / trải nhiều split / UNSPECIFIED).

## 5. Quy tắc chạy

1. Chỉ chạy khi chủ dự án **đồng ý trong chat**. Lệnh cần cờ `--confirm "TOI-DONG-Y-CHAY-TEST-MOT-LAN"`.
2. **Chạy một lần.** Script ghi `TEST_RUN.lock` (thời điểm, SHA-256 giao thức, SHA-256 kết quả) và từ chối chạy lại.
3. Nếu lần chạy gặp lỗi kỹ thuật trước khi tính chỉ số (ví dụ hết RAM), được chạy lại sau khi sửa lỗi kỹ thuật. Lỗi và cách sửa phải ghi vào báo cáo; không đổi mô hình hay ngưỡng.
4. Kết quả được báo cáo **đầy đủ, kể cả khi xấu hơn val**. Không chỉnh mô hình sau khi xem test. Nếu cần cải tiến thì làm trên train / val và cần một tập đánh giá độc lập mới (xem §6).

## 6. Giới hạn đã biết trước

- AMLWorld là dữ liệu **mô phỏng** của IBM. Kết quả test là đánh giá độc lập **trong cùng bộ sinh dữ liệu**, không phải trên dữ liệu ngân hàng thật.
- Đặc trưng tích lũy lệch phân bố theo thời gian (Phase 1). Test nằm ngay sau val nên độ lệch nhỏ hơn triển khai thật.
- Phương án đánh giá độc lập bổ sung (đề xuất, chưa làm):
  - HI-Large hoặc LI-Medium, cùng bộ sinh nhưng tham số khác;
  - dữ liệu ngân hàng thật đã ẩn danh, nếu có.
