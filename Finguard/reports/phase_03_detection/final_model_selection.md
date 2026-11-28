# Final Model Selection — Phase 3, Task 7

## 1. Quy tắc (đặt trước khi xem kết quả, ghi trong docstring `scripts/phase3_benchmark.py`)

1. Chỉ chọn trong các cấu hình **không có rò rỉ đã biết**.
2. Chọn theo **AUPRC val-chọn** (nửa đầu val). Val-báo-cáo và test không tham gia lựa chọn.
3. Nếu cấu hình tốt nhất hơn cấu hình đơn giản hơn kế tiếp **< 0,005** thì chọn bản đơn giản hơn. Thứ tự độ phức tạp: M0s < M1s < M2s.

### Sửa lỗi trong cài đặt quy tắc (ghi nhận minh bạch)

Bản cài đặt đầu tiên xếp cả **M3s, M4s** vào nhóm không rò rỉ và chọn **M3s** cho HI-Medium. Khi kiểm tra lại, mình thấy hai cấu hình này trộn điểm **DRRE R7**, mà DRRE R7 được học trên **đủ 14/14 cột gốc phụ thuộc thứ tự dòng cùng phút** (đã kiểm `feature_columns` trong checkpoint). Như vậy M3s/M4s **có** rò rỉ đã biết, trái với điều 1 của quy tắc. Mình đã sửa danh sách ứng viên thành {M0s, M1s, M2s} rồi áp lại quy tắc bằng lệnh `select` (không tính lại điểm). Lựa chọn ban đầu vẫn được giữ trong `phase3_<bộ>.json`, ở khóa `selection_initial_implementation`. Việc sửa chỉ dựa trên định nghĩa "rò rỉ", không dựa trên điểm val-báo-cáo (M3s còn có AUPRC val-báo-cáo cao hơn M2s).

## 2. Kết quả áp quy tắc

### HI-Medium (bộ dữ liệu chính, mô hình đang chạy trên web)

| Ứng viên | Cột | AUPRC val-chọn | AUPRC val-báo-cáo | Δ vs M0s [KTC 95%] |
|---|---|---|---|---|
| M0s | 28 | 0,5583 | 0,5256 | — |
| M1s | 34 | 0,5468 | 0,5193 | −0,006 [−0,015; +0,003] |
| **M2s** | **42** | **0,5713** | **0,5368** | **+0,011 [+0,003; +0,020]** |

→ **Chọn M2s** = GBDT trên 28 cột strict (14 cột gốc nghiêm ngặt + 4 cột gốc không phụ thuộc thứ tự + 10 cột kịch bản) **+ 14 cột mạng lưới** (FAN-IN 5, FAN-OUT 6, Intermediary 3). Nó hơn M0s 0,013 trên val-chọn (> 0,005), và lợi ích giữ được trên val-báo-cáo với KTC 95% dương.

### HI-Small

| Ứng viên | AUPRC val-chọn | AUPRC val-báo-cáo |
|---|---|---|
| M0s | 0,4531 | 0,4950 |
| **M1s** (được chọn) | **0,4607** | 0,4842 |
| M2s | 0,4606 | 0,4892 |

→ Quy tắc chọn **M1s** (hơn M0s 0,0076 trên val-chọn), nhưng trên val-báo-cáo M1s **kém** M0s: −0,011 [−0,030; +0,010]. Vì vậy, trên HI-Small không có bằng chứng rằng đặc trưng mới giúp ích; chuỗi thời gian HI-Small quá ngắn so với cửa sổ 7 ngày (Phase 2). **Kết luận chính dựa trên HI-Medium.**

## 3. Đánh giá theo 6 tiêu chí của đặc tả (HI-Medium)

| Tiêu chí | M0 (đang chạy) | M0s | **M2s (chọn)** | M4 (điểm cao nhất) |
|---|---|---|---|---|
| Hiệu năng val-báo-cáo (AUPRC) | 0,575 | 0,526 | 0,537 | **0,603** |
| Độ bền | ⚠ phụ thuộc thứ tự dòng cùng phút | ✅ | ✅ | ⚠ thứ tự + DRRE chưa strict |
| Vụ mới, chưa gặp lúc học (top-1000, n = 69) | 0,30 | 0,55 | **0,58** | — |
| Độ phức tạp | 28 cột | 28 cột | 42 cột | 48 cột + DRRE (học sâu, đồ thị) |
| Thời gian suy luận | 2,7 µs/GD | 2,4 µs/GD | 2,5 µs/GD | 2,9 µs + DRRE (~1,2 ms/GD) |
| Khả năng giải thích | SHAP đầy đủ | SHAP đầy đủ | **SHAP đầy đủ** | SHAP chỉ phần GBDT |
| Đóng góp cho kiểu mục tiêu (so M0s, top-1000) | — | — | STACK +0,07, CYCLE +0,05, RANDOM +0,06; FAN-IN −0,02 | — |

**M4 không phải lựa chọn tốt nhất**, dù có AUPRC cao nhất: điểm của nó dựa một phần vào thứ tự ghi file của bộ sinh dữ liệu, thứ không tồn tại khi chạy thời gian thực trên dữ liệu ngân hàng thật.

### Ngưỡng cảnh báo của M2s (chọn trên val-chọn, đo trên val-báo-cáo HI-Medium)

| Mức | Tỷ lệ cảnh báo | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| 🔴 Chặn ngay | 0,075% | 68,9% | 46,4% | 0,555 | 2,3·10⁻⁴ |
| 🟡 Cần xác minh | 0,311% | 23,9% | 66,7% | 0,352 | 2,4·10⁻³ |

## 4. Checkpoint

Mọi mô hình Phase 3 được lưu riêng ở `Finguard/models/fa2_phase3/<bộ>/` (không ghi đè mô hình cũ, không đưa lên git):

- HI-Medium: `G_M2s.joblib` (được chọn), `G_M0.joblib` (M0 tái lập), `G_M0s.joblib` và 13 biến thể ablation.
- HI-Small: `G_M0s_RT.joblib` (được chọn) và 15 biến thể.

Web **chưa** đổi mô hình. Việc chuyển web sang M2s thuộc bước tích hợp sản phẩm (Phase 8), sau đánh giá test.

## 5. Đề xuất tiếp theo

1. **Học lại DRRE trên cột strict** (khoảng 4 epoch HI-Medium, nhiều giờ). Đây là điều kiện để M3s/M4s hợp lệ; với trọng số trộn 0,10–0,15, DRRE có thể bổ sung khoảng +0,01–0,02.
2. **Phase 8**: chạy test HI-Medium **một lần** cho M0, M0s và M2s (đã chốt ở đây), 5 seed GBDT, và split theo vụ để đánh giá cấp mạng lưới.
3. **UNSPECIFIED** (39% số dương, gần như không bắt được ở top-1000): cần phân tích lỗi riêng. Đặc trưng mạng lưới không giúp nhóm này.
4. Cửa sổ RFD 72 giờ so với 168 giờ trên HI-Medium (Phase 2 khuyến nghị) chưa được thử ở Phase 3.

## 6. Tiêu chí nghiệm thu Phase 3

| Tiêu chí | Kết quả |
|---|---|
| Tái lập baseline hoặc giải thích sai lệch | ✅ lệch 3·10⁻⁸, AUPRC 0,59424 so với 0,5942 công bố |
| Có benchmark M0–M4 | ✅ `model_benchmark.csv` (10 cấu hình × 2 bộ dữ liệu) |
| Có ablation | ✅ `ablation_study.md` (16 mô hình GBDT × 2 bộ + DRRE riêng) |
| Có giải thích mô hình | ✅ `shap_analysis.md` |
| Chọn cấu hình dựa trên validation | ✅ quy tắc đặt trước, chỉ dùng val-chọn (kèm ghi nhận lần sửa cài đặt) |
| Chưa dùng test để chọn mô hình | ✅ test không được đọc ở Phase 3 |
