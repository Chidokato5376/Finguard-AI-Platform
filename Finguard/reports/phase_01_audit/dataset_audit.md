# Dataset Audit — IBM AMLWorld HI-Small & HI-Medium (Phase 1)

*Đo trực tiếp trên file gốc ngày 28/11/2026 bằng script chỉ đọc (đọc theo khối 2 triệu dòng, băm từng dòng để tìm trùng lặp). Không sửa, không ghi đè dữ liệu nào.*

## 1. Tệp và kích thước

| | HI-Small | HI-Medium |
|---|---|---|
| `*_Trans.csv` | 475,7 MB · **5.078.345 dòng** · 11 cột | 3,03 GB · **31.898.238 dòng** · 11 cột |
| `*_Patterns.txt` | 370 vụ, 3.209 giao dịch | 2.756 vụ, 22.743 giao dịch |
| `*_accounts.csv` | 518.581 tài khoản · 166.207 thực thể | 2.087.786 tài khoản · 668.138 thực thể |
| Thời gian | 01/09/2022 00:00 → 18/09/2022 16:18 | 01/09/2022 00:00 → 28/09/2022 15:58 |
| Thời gian đọc | 17 s | 141 s |

## 2. Lược đồ (schema) giao dịch

| Trường gốc | Kiểu | Thiếu | Ánh xạ trong pipeline |
|---|---|---|---|
| `Timestamp` | chuỗi `YYYY/MM/DD HH:MM` (độ phân giải **phút**) | 0 | `timestamp` |
| `From Bank` | mã ngân hàng (chuỗi số, có số 0 đầu) | 0 | ghép thành `account_id = bank_account` |
| `Account` | mã hex tài khoản gửi | 0 | 〃 |
| `To Bank` | mã ngân hàng nhận | 0 | ghép thành `counterparty_id` |
| `Account` (cột thứ 2) | mã hex tài khoản nhận | 0 | 〃 |
| `Amount Received` | số thực | 0 | **không dùng** |
| `Receiving Currency` | 15 loại | 0 | chỉ dùng tạo `is_fx` (đã loại khỏi mô hình) |
| `Amount Paid` | số thực | 0 | `amount` (KHÔNG quy đổi tiền tệ) |
| `Payment Currency` | 15 loại | 0 | `currency`; quy USD trong `cross_bank_fx` |
| `Payment Format` | 7 loại | 0 | `channel` → `channel_encoded` |
| `Is Laundering` | 0/1 | 0 | `label` |

- **Không có mã giao dịch (transaction ID)** trong dữ liệu gốc → không kiểm tra được "trùng ID"; định danh giao dịch trên web (`TX-xxxxxx`) là số thứ tự trong khung mẫu, không phải ID gốc.
- **Không có** số dư tài khoản, thiết bị, IP, KYC chi tiết. Các cột `device_id`, `ip_country`, `is_synthetic_field` trong parquet đã xử lý là di sản lược đồ chung: **100% rỗng** ở mọi split (đã kiểm tra).
- `*_accounts.csv` có `Bank Name, Bank ID, Account Number, Entity ID, Entity Name` (không thiếu). Một thực thể có trung bình 3,1 tài khoản (31–38% thực thể có > 1 tài khoản; tối đa 7.820 / 8.638). **Pipeline hiện chưa dùng file này.**

## 3. Chất lượng dữ liệu

| Kiểm tra | HI-Small | HI-Medium | Nhận định |
|---|---|---|---|
| Giá trị thiếu (11 cột) | 0 | 0 | Sạch |
| Dòng trùng hoàn toàn (thừa) | 9 (9 nhóm) | 20 (20 nhóm) | Không có ID nên không phân biệt được trùng thật với 2 giao dịch giống hệt trong cùng phút; pipeline **giữ nguyên** |
| Timestamp không hợp lệ | 0 | 0 | |
| Số tiền ≤ 0 | 0 | 0 | Nhỏ nhất 1e-6 |
| Tự chuyển (gửi = nhận) | 591.212 (11,6%) | 2.561.860 (8,0%) | Chủ yếu kênh Reinvestment; vẫn là cạnh trong đồ thị |
| Đổi tiền (tiền nhận ≠ tiền trả) | 72.170 | 485.144 | `is_fx` là dấu hiệu loại trừ do bộ sinh (đã loại khỏi mô hình) |
| Thứ tự trong cùng phút | — | — | Nhiều giao dịch cùng phút, thứ tự trong file không mang nghĩa (xem `feature_audit.csv`) |

### Phân phối số tiền (`Amount Paid`, đơn vị tiền tệ thanh toán, KHÔNG quy đổi)

| Phân vị | HI-Small | HI-Medium |
|---|---|---|
| 1% | 0,018 | 0,038 |
| 25% | 184,5 | 209,2 |
| 50% | 1.414,5 | 1.471,5 |
| 75% | 12.297,8 | 11.757,8 |
| 99% | 13,5 triệu | 10,7 triệu |
| 99,9% | 416 triệu | 295 triệu |
| Lớn nhất | 1,05·10¹² | 8,16·10¹² |

Phân phối lệch rất mạnh và trộn 15 loại tiền tệ (gồm Bitcoin) → các đặc trưng dựa trên `amount` thô so sánh khác loại tiền; chỉ `cb_log_amount_usd` quy đổi (tỷ giá dựng từ train).

### Định danh

| | HI-Small | HI-Medium |
|---|---|---|
| Tài khoản gửi khác nhau | 496.999 | 2.013.639 |
| Tài khoản nhận khác nhau | 420.640 | 1.689.937 |
| Tài khoản (hợp) | 515.088 | 2.077.023 |
| Mã ngân hàng khác nhau | 30.528 | 122.394 |

### Hình thức thanh toán và nhãn

| Hình thức | HI-Medium: số dòng | nhãn dương | HI-Small: nhãn dương |
|---|---|---|---|
| Cheque | 12.280.058 | 2.220 | 324 |
| Credit Card | 8.777.816 | 1.354 | 206 |
| ACH | 3.868.410 | **30.746 (87,3%)** | 4.483 (86,6%) |
| Cash | 3.217.531 | 666 | 108 |
| Reinvestment | 1.945.611 | **0** | 0 |
| Wire | 1.119.774 | **0** | 0 |
| Bitcoin | 689.038 | 244 | 56 |

→ Xác nhận lý do loại `wire`, `reinvestment` khỏi vũ trụ chấm điểm (0 nhãn dương). ACH chiếm ~87% nhãn dương — một tín hiệu mạnh nhưng có thể là đặc tính của bộ sinh, cần thận trọng khi suy rộng ra thực tế.

## 4. Nhãn theo thời gian — "đuôi" dữ liệu

| | HI-Small | HI-Medium |
|---|---|---|
| Nhãn dương toàn file | 5.177 (0,102%) | 35.230 (0,110%) |
| Ngày "đuôi" (lưu lượng hợp lệ đã tắt) | 11–18/09: **1.108 dòng, 655 nhãn dương (59%)** | 17–28/09: **6.987 dòng, 4.084 nhãn dương (58%)** |

Ở các ngày đuôi, bộ sinh vẫn tạo giao dịch rửa tiền khi giao dịch hợp lệ đã dừng → tỷ lệ nhãn dương vô lý. Pipeline đã tách phần này ra `amlworld_drift.parquet`; kiểm tra khớp: train + val + test + đuôi = tổng file (HI-Small: 3.554.065 + 761.585 + 761.587 + 1.108 = 5.078.345; nhãn 2.856 + 760 + 906 + 655 = 5.177. HI-Medium: 22.323.875 + 4.783.687 + 4.783.689 + 6.987 = 31.898.238; nhãn 21.077 + 5.489 + 4.580 + 4.084 = 35.230).

## 5. Bộ dữ liệu đã xử lý (đang dùng cho kết quả)

| Split | HI-Small (`processed_aml_v2`) | HI-Medium (`processed_hi_medium`) |
|---|---|---|
| Train | 3.554.065 dòng · 2.856 dương (0,080%) · 01/09 00:00 → 07/09 14:52 | 22.323.875 · 21.077 (0,094%) · 01/09 00:00 → 12/09 14:19 |
| Val | 761.585 · 760 (0,100%) · → 09/09 03:14 | 4.783.687 · 5.489 (0,115%) · → 15/09 01:24 |
| Test | 761.587 · 906 (0,119%) · → 10/09 23:59 | 4.783.689 · 4.580 (0,096%) · → 16/09 23:59 |
| Vũ trụ chấm điểm (val) | 733.086 dòng | 4.603.545 dòng |
| Số cột parquet | 34 | 34 |

- Mọi nhãn dương đều nằm trong vũ trụ chấm điểm.
- Tỷ lệ nhãn dương thay đổi giữa các split (HI-Medium: 0,094% → 0,115% → 0,096%) → các chỉ số phụ thuộc tỷ lệ nền (AUPRC, Precision@K) không so trực tiếp giữa split.
- Mười đặc trưng kịch bản (mc_, cb_, cy_) nằm trong kho `scenarios/store`, ghép theo dòng khi đọc.

## 6. Trường dữ liệu dùng được cho nghiên cứu Rapid Fund Dispersion

| Cần cho RFD | Có trong dữ liệu? | Trường |
|---|---|---|
| Người gửi / người nhận, chiều dòng tiền | ✅ | From Bank+Account → To Bank+Account |
| Thời điểm | ✅ (độ phân giải phút) | Timestamp |
| Số tiền, tiền tệ | ✅ | Amount Paid/Received, Payment/Receiving Currency |
| Kênh | ✅ | Payment Format |
| Nhãn rửa tiền cấp giao dịch | ✅ | Is Laundering |
| Nhóm giao dịch thuộc cùng một vụ + kiểu hình | ✅ (một phần nhãn dương) | `*_Patterns.txt` |
| Thực thể sở hữu nhiều tài khoản | ✅ (chưa dùng) | `*_accounts.csv` |
| Số dư / ghép nối chính xác "đồng tiền nào đi đâu" | ❌ | — |
| Mã giao dịch | ❌ | — |
| Thiết bị, IP, KYC, nghề nghiệp | ❌ | — |

Không tạo thêm cột hay suy đoán nhãn trong Phase 1.
