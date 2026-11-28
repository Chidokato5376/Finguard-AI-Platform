# Network Risk Scoring — Phase 4, Task 7

*Mã: `src/network/scoring.py`. Kiểm định: `scripts/phase4_network.py`, mục `nri_evaluation_report_period` trong `phase4_<bộ>.json`.*

## 1. Nguyên tắc tổng hợp

Mỗi mạng con có **hai trục độc lập**, **không cộng** với nhau:

| Trục | Nội dung | Dùng để |
|---|---|---|
| **Bằng chứng mô hình**: `nri_model` | `1 − Π(1 − pₑ)` trên *k* = 5 giao dịch có xác suất cao nhất của mạng con (*noisy-OR*). pₑ là xác suất ước tính của giao dịch e: điểm mô hình M2s qua hiệu chỉnh isotonic học trên **val-chọn** | Xếp hạng mạng con cho cán bộ |
| **Bằng chứng cấu trúc** | Loại mẫu + các số đo của mẫu (số nguồn/đích, HHI, thời gian giữ tiền, tỷ lệ USD ra/vào, số tầng, cắt do giới hạn) | Lọc, giải thích, ghi vào hồ sơ |

**Không** tạo một "điểm tổng" bằng cách cộng điểm giao dịch, tài khoản và cấu trúc với trọng số tự đặt. Không có ground truth cấp mạng lưới để chọn hay kiểm định các trọng số đó.

### Diễn giải `nri_model`

- Nếu các giao dịch độc lập, `nri_model` sẽ là xác suất có ít nhất một giao dịch rửa tiền trong *k* giao dịch đó. Trong một mạng lưới, giao dịch **không** độc lập, nên đây là **chỉ báo xếp hạng**, **không phải xác suất rửa tiền đã hiệu chuẩn ở cấp mạng lưới**. Trên web và trong hồ sơ, nó được gọi là "Chỉ báo rủi ro mạng lưới", không gọi là "xác suất".
- Dùng *k* giao dịch cao nhất (không dùng mọi giao dịch) để mạng con lớn không tự động có chỉ báo cao chỉ vì nhiều cạnh.

## 2. Kiểm định (mạng con bắt đầu trong val-báo-cáo; hiệu chỉnh học trên val-chọn)

Nhãn kiểm định: mạng con chứa ≥ 1 giao dịch có nhãn rửa tiền.

| HI-Medium | Số mạng con | Tỷ lệ dương | AUPRC `nri_model` | AUPRC xác suất GD lớn nhất | AUPRC chỉ theo cấu trúc* | Precision@50 theo `nri_model` |
|---|---|---|---|---|---|---|
| **Tất cả** | 2.148 | 20,8% | **0,722** | 0,701 | 0,167 | **1,00** |
| CHAIN | 540 | 35,0% | **0,847** | 0,832 | 0,396 | 0,94 |
| RELAY | 644 | 27,5% | **0,814** | 0,800 | 0,336 | 1,00 |
| FAN_IN | 963 | 8,3% | 0,121 | 0,103 | 0,096 | 0,08 |

| HI-Small | Số mạng con | Tỷ lệ dương | AUPRC `nri_model` | AUPRC chỉ theo cấu trúc* | Precision@50 |
|---|---|---|---|---|---|
| Tất cả | 306 | 22,2% | **0,692** | 0,183 | 0,78 |

\* Xếp theo số đo cấu trúc chính của từng loại: số nguồn/đích (FAN), số liên kết (RELAY), số tầng (CHAIN).

**Kết luận:**
- Bằng chứng mô hình xếp hạng mạng con tốt hơn hẳn cấu trúc (0,72 so với 0,17).
- Noisy-OR trên top-5 tốt hơn một chút so với chỉ lấy giao dịch cao nhất (0,722 so với 0,701). Gộp nhiều giao dịch nghi vấn có ích.
- FAN_IN là điểm yếu: cả hai trục đều gần như không phân biệt được.

## 3. Cách hiển thị đề xuất (cho Phase 5)

```
NET  RL-C73B0911B9   Chỉ báo rủi ro mạng lưới: 1,00 (top-5 giao dịch)   [không phải xác suất]
     Mẫu: RELAY — 3 nguồn → trung gian B009340_804682F80 → 4 đích; 6 liên kết nhận→chuyển
     Giữ tiền: trung vị 3,0 giờ (ngắn nhất 0,13 giờ) · USD ra/vào: 0,56 · 1 cặp nguồn–đích lặp lại
     Giới hạn: không có số dư — không khẳng định đồng tiền ra là đồng tiền vào
```

## 4. Việc cần làm tiếp

- Hiệu chỉnh ở cấp mạng lưới khi có nhãn cấp vụ được tách theo thời gian (split theo vụ, Phase 8).
- Khi DRRE được học lại trên cột strict, có thể thêm trục thứ ba "bằng chứng biểu diễn".
