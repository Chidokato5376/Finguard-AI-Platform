# FAN-OUT Detection — Phase 4, Task 3

*Mã: `src/network/detect.py::fan_patterns(side="out")`. Số liệu: `phase4_<bộ>.json`.*

## 1. Định nghĩa

Đối xứng với FAN-IN: với mỗi tài khoản *h*, chọn cửa sổ `(t − W, t]` có **nhiều đích khác nhau nhất** trong các khoản *h* chuyển đi. Tham số `fan_out`: `window_hours` = 72, `min_partners` = 5, `max_node_degree` = 200, cùng điều kiện neo vào cảnh báo.

Bằng chứng: số đích, số giao dịch, tổng USD, HHI theo đích, độ dài đợt phân tán, hệ số biến thiên số tiền, và **chỉ báo chia nhỏ** `share_similar_amounts` = tỷ lệ khoản ra nằm trong ±10% trung vị (tham số `similar_amount_tolerance`). AMLWorld không có thông tin ngưỡng báo cáo hay hạn mức, nên chỉ báo chia nhỏ chỉ dựa trên độ đều của số tiền.

## 2. Kết quả trên HI-Medium val

| Chế độ | Số mạng con | Có ≥ 1 GD rửa tiền | Kỳ vọng ngẫu nhiên | Gấp | Bao phủ vụ mục tiêu* |
|---|---|---|---|---|---|
| Thuần cấu trúc, W 72 h, k = 5 | 29.447 | 1,2% | ~1,8% | **0,65× (kém hơn ngẫu nhiên)** | 44% |
| **Neo vào cảnh báo (mặc định)** | **435** | **77,5%** | 2,0% | **38,8×** | 43% |

\* 335 vụ FAN-OUT, GATHER-SCATTER, SCATTER-GATHER có ≥ 2 giao dịch trong val.

- **Thuần cấu trúc, FAN-OUT vô dụng trên AMLWorld**: ở mọi cấu hình đã thử (24/72 h × k = 3/5/8), tỷ lệ chứa rửa tiền chỉ bằng 0,6–1,0 lần ngẫu nhiên. Rất nhiều tài khoản bình thường chi tiền cho nhiều đích trong vài ngày.
- Khi neo vào cảnh báo, FAN-OUT là bộ phát hiện **chính xác nhất**: 77,5% mạng con chứa giao dịch rửa tiền, gần như giữ nguyên độ bao phủ vụ (43% so với 44%) với ít hơn 68 lần số mạng con.
- Ví dụ `FO-7F13A9E780` (HI-Medium): 8 đích, 11 giao dịch trong 23,9 giờ, 7 giao dịch có nhãn rửa tiền (kiểu SCATTER-GATHER). HHI theo đích = 0,999: gần như toàn bộ tiền dồn vào một đích, các đích còn lại nhận khoản nhỏ.

## 3. Độ nhạy (thuần cấu trúc, HI-Medium)

| Cửa sổ | k | Số mạng con | Có rửa tiền | Gấp ngẫu nhiên | Bao phủ vụ |
|---|---|---|---|---|---|
| 24 h | 3 | 96.394 | 0,9% | 1,02× | 72% |
| 24 h | 5 | 23.958 | 1,3% | 0,92× | 34% |
| 24 h | 8 | 3.799 | 1,7% | 0,83× | 9% |
| 72 h | 3 | 121.240 | 0,8% | 0,77× | 78% |
| 72 h | 5 | 29.447 | 1,2% | 0,65× | 44% |
| 72 h | 8 | 4.926 | 1,8% | 0,59× | 17% |

## 4. Giới hạn

- Chỉ báo chia nhỏ không có ngưỡng pháp lý để so (dữ liệu mô phỏng quốc tế, nhiều tiền tệ).
- FAN-OUT thuần cấu trúc không nên dùng làm nguồn cảnh báo độc lập. Chỉ nên dùng như **bằng chứng giải thích** cho cảnh báo của mô hình.
