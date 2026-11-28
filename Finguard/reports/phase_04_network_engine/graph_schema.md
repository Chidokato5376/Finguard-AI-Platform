# Graph Schema — Phase 4, Task 1

*Mã: `src/network/graph.py` (`TemporalGraph`). Cấu hình: `config/fa2_network.yaml`. Chạy: `scripts/phase4_network.py`.*

## 1. Đồ thị có hướng theo thời gian

| Thành phần | Định nghĩa | Nguồn trường |
|---|---|---|
| **Node** | Tài khoản `B<mã ngân hàng>_<số tài khoản>` | `From Bank`+`Account`, `To Bank`+`Account` |
| **Cạnh có hướng** | Một giao dịch, gửi → nhận. Đa đồ thị: hai tài khoản có thể có nhiều cạnh | mỗi dòng `*_Trans.csv` |
| Thuộc tính cạnh | `eid` (mã trong đồ thị) · `row` (chỉ số dòng gốc trong split) · `t` (Unix giây, độ phân giải phút) · `usd` (quy USD, tỷ giá học trên train) · `channel` · `score` (điểm mô hình Phase 3, có thể trống) · `key` | `Timestamp`, `Amount Paid`, `Payment Currency`, `Payment Format` |
| `key` (khóa ổn định) | `gửi|nhận|YYYY-MM-DDTHH:MM|số tiền gốc` | Dùng để tạo mã mạng con ổn định giữa các lần chạy |
| Bỏ khỏi đồ thị | Giao dịch tự chuyển (gửi = nhận), cấu hình `graph.drop_self_loops` | 2,56 triệu dòng HI-Medium (chủ yếu Reinvestment) |

**Không** đưa vào đồ thị: nhãn `Is Laundering`, kiểu hình, mã vụ. Engine không đọc nhãn; nhãn chỉ dùng để kiểm định trong `scripts/phase4_network.py`.

## 2. Lưu trữ & truy vấn

- Bảng cạnh pandas + hai chỉ mục CSR: `in_order/in_ptr` (cạnh vào theo người nhận, sắp theo thời gian) và `out_order/out_ptr` (cạnh ra theo người gửi). Truy vấn cạnh vào/ra của một tài khoản là O(1) + độ dài kết quả.
- Quan hệ thời gian được giữ nguyên: mọi bộ phát hiện làm việc trên thứ tự thời gian của cạnh. Liên kết "nhận rồi chuyển" yêu cầu khoản vào có thời điểm **nhỏ hơn hẳn** khoản ra, nên giao dịch cùng phút không được nối với nhau.

## 3. Quy mô đã dựng (val, 28/11/2026)

| | HI-Small val | HI-Medium val |
|---|---|---|
| Tài khoản (node) | 248.494 | 960.332 |
| Giao dịch (cạnh, đã bỏ tự chuyển) | 745.292 | 4.689.430 |
| Giao dịch rửa tiền (chỉ để kiểm định) | 760 | 5.478 |
| Liên kết nhận→chuyển (≤ 72 giờ) | 294.263 | 2.307.036 |
| Thời gian dựng | 1,8 s | 13,7 s |

## 4. Giới hạn của lược đồ

- Không có số dư → không ghép nối được "đồng tiền nào đi đâu"; liên kết nhận→chuyển là **ghép theo thời gian gần nhất** (heuristic), không phải truy vết dòng tiền.
- Độ phân giải phút → thứ tự giao dịch trong cùng phút không xác định được, nên chúng không được nối với nhau.
- Không có thực thể sở hữu trong đồ thị (`*_accounts.csv` chưa dùng). Nhiều tài khoản của cùng một chủ được xem là các node khác nhau.
