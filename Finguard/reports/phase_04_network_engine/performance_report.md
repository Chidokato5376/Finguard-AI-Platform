# Performance Report — Phase 4, Task 8

*Đo bằng `scripts/phase4_network.py` ngày 28/11/2026 trên laptop Windows 11 (32 GB RAM, chạy pin), Python 3.10, một tiến trình. RSS đo bằng `psutil` sau mỗi bước, là xấp xỉ đỉnh bộ nhớ.*

| Bước | HI-Small val | HI-Medium val | Tỷ lệ Medium/Small |
|---|---|---|---|
| Quy mô đồ thị | 248.494 tài khoản · 745.292 giao dịch | 960.332 · 4.689.430 | 6,3× cạnh |
| Nạp dữ liệu + điểm + hiệu chỉnh | 1,5 s | 6,6 s | |
| **Dựng đồ thị** (CSR, khóa ổn định) | 1,8 s | **13,7 s** | 7,6× |
| FAN_IN (vectơ hóa) | 1,0 s | 10,5 s | |
| FAN_OUT | 2,9 s | 18,1 s | |
| Liên kết nhận→chuyển + RELAY | 1,6 s (294.263 liên kết) | 11,8 s (2.307.036 liên kết) | |
| GATHER_SCATTER | < 0,01 s | 0,01 s | |
| CHAIN (mở rộng từ 2.287 / 14.386 hạt giống) | 0,2 s | 2,3 s | |
| **Trích mạng con** | 0,5 s (1.420 mạng) | 3,6 s (11.129 mạng) | |
| **Tổng phát hiện** | **6,3 s** | **46,3 s** | 7,4× |
| RSS sau dựng đồ thị | 0,91 GB | 4,00 GB | |
| RSS sau phát hiện (≈ đỉnh) | 0,94 GB | **4,17 GB** | |

## Khả năng mở rộng

- Thời gian và bộ nhớ tăng **gần tuyến tính** theo số cạnh (6,3× cạnh → 7,4× thời gian, 4,4× bộ nhớ).
- Ngoại suy cho toàn bộ HI-Medium (31,9 triệu cạnh, gấp khoảng 6,8 lần val): khoảng 5–6 phút và khoảng 25–30 GB. Sát giới hạn RAM laptop 32 GB, nên với dữ liệu đầy đủ cần chạy theo khối thời gian (ví dụ từng ngày, chồng lấn bằng cửa sổ dài nhất).
- **Neo vào cảnh báo là then chốt về hiệu năng**: chế độ thuần cấu trúc trên HI-Small mất **114 s** và sinh 66.241 mạng con (RELAY 58.131), so với 6,3 s và 1.420 mạng con khi neo. Phần lớn thời gian khi không neo nằm ở dựng 58.000 mạng con RELAY bằng vòng lặp Python.
- Kiểm soát bùng nổ: `max_node_degree` = 200 loại tài khoản hoạt động cực lớn khỏi FAN và RELAY; `chain.max_depth` = 4 và `chain.max_nodes` = 60 giới hạn mỗi lần mở rộng (0,3% chuỗi bị cắt trên HI-Medium).

## Tối ưu tiếp theo (chưa cần cho prototype)

- Dựng mạng con FAN và RELAY hoàn toàn vectơ hóa (hiện vẫn lặp Python theo tài khoản được chọn).
- Chạy theo khối thời gian để xử lý toàn tuyến HI-Medium hoặc HI-Large.
- Lưu sẵn chỉ mục CSR dạng Parquet hoặc NumPy để web nạp nhanh (Phase 5).
