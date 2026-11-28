# FAN-IN Detection — Phase 4, Task 2

*Mã: `src/network/detect.py::fan_patterns(side="in")`. Kiểm định trên val (nhãn và vụ thật của AMLWorld, engine không đọc nhãn). Số liệu: `phase4_<bộ>.json`.*

## 1. Định nghĩa

Với mỗi tài khoản *h*, xét mọi cửa sổ `(t − W, t]` kết thúc tại một khoản vào của *h*. Chọn cửa sổ có **nhiều nguồn khác nhau nhất**. *h* là mẫu FAN_IN nếu:

| Điều kiện | Tham số (`fan_in`) | Mặc định |
|---|---|---|
| Số nguồn khác nhau trong cửa sổ ≥ k | `min_partners` | 5 |
| Độ dài cửa sổ | `window_hours` | 72 (Phase 2: cửa sổ cho tín hiệu FAN-IN mạnh nhất) |
| Tổng bậc của tài khoản ≤ D (loại cửa hàng, quỹ hoạt động cực lớn) | `max_node_degree` | 200 |
| Chứa ≥ 1 giao dịch bị mô hình cảnh báo | `anchor.require_alert_edge` | bật |

Bằng chứng ghi lại: số nguồn, số giao dịch, tổng USD, **chỉ số tập trung nguồn** HHI = Σ(tỷ trọng USD của từng nguồn)², độ dài thực tế của đợt gom (giờ), hệ số biến thiên số tiền. Cách đếm nguồn khác nhau trong cửa sổ dùng lại `DistinctIndex` (Phase 2), vectơ hóa trên toàn bộ cạnh.

## 2. Kết quả trên HI-Medium val

| Chế độ | Số mạng con | Có ≥ 1 GD rửa tiền | Kỳ vọng ngẫu nhiên (cùng kích thước) | Gấp | Bao phủ vụ mục tiêu* |
|---|---|---|---|---|---|
| Thuần cấu trúc (không neo), W 72 h, k = 5 | 8.068 | 6,4% | ~1,5% | 4,3× | 36% |
| **Neo vào cảnh báo (mặc định)** | **2.715** | **12,5%** | 1,6% | **8,1×** | 36% |

\* Vụ thuộc FAN-IN, GATHER-SCATTER, SCATTER-GATHER có ≥ 2 giao dịch trong val (352 vụ); "bao phủ" = mạng con chạm ít nhất một giao dịch rửa tiền của vụ.

- Trong các mạng con có rửa tiền, chỉ **35%** có kiểu hình chiếm đa số thuộc nhóm FAN-IN mục tiêu. Mẫu "gom từ nhiều nguồn" trong dữ liệu xuất hiện ở nhiều kiểu rửa tiền khác, và cả ở tài khoản bình thường.
- Tìm thêm được **145** giao dịch rửa tiền mà mô hình **không** cảnh báo; nhiều nhất trong các bộ phát hiện.
- Xếp hạng trong nhóm FAN-IN (val-báo-cáo, 963 mạng con): AUPRC chỉ báo mô hình 0,121, theo cấu trúc 0,096. **FAN-IN là mẫu khó xếp hạng nhất**: cả mô hình lẫn cấu trúc đều yếu.

## 3. Độ nhạy ngưỡng (thuần cấu trúc, HI-Medium)

| Cửa sổ | k | Số mạng con | Có rửa tiền | Gấp ngẫu nhiên | Bao phủ vụ |
|---|---|---|---|---|---|
| 24 h | 3 | 43.901 | 2,7% | 4,0× | 70% |
| 24 h | 5 | 6.368 | 7,0% | 4,8× | 22% |
| 24 h | 8 | 3.016 | 7,8% | 3,4× | 2% |
| 72 h | 3 | 48.446 | 2,7% | 3,0× | 77% |
| **72 h** | **5** | **8.068** | **6,4%** | **4,3×** | **36%** |
| 72 h | 8 | 3.176 | 8,2% | 3,7× | 9% |

Đánh đổi rõ: k = 3 bao phủ 70–77% số vụ nhưng sinh khoảng 45.000 mạng con; k = 8 chính xác hơn một chút nhưng gần như bỏ hết các vụ. Mặc định (72 h, k = 5) là điểm cân bằng. Ngân hàng nên chỉnh theo năng lực điều tra. HI-Small cho cùng xu hướng (`phase4_hi_small.json`).

## 4. Giới hạn

- Vụ FAN-IN trong AMLWorld kéo dài trung vị 119 giờ, dài hơn cửa sổ 72 h, nên một vụ có thể bị cắt thành nhiều cửa sổ.
- Mỗi tài khoản chỉ báo cáo **một** cửa sổ mạnh nhất trong kỳ.
- Chỉ dùng số nguồn khác nhau, chưa dùng "nguồn mới so với lịch sử" (đã có ở cấp giao dịch: `fi_new_sender_ratio_24h`).
