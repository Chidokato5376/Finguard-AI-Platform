"""FA 2.0 Phase 4 — Rapid Fund Dispersion Engine.

Đồ thị giao dịch có hướng theo thời gian (graph.py), bộ phát hiện FAN-IN / FAN-OUT / chuyển tiếp /
chuỗi nhiều tầng / gom-rồi-tỏa và trích mạng con có mã ổn định (detect.py), chỉ báo rủi ro mạng
lưới (scoring.py). Cấu hình: config/fa2_network.yaml.

Giới hạn cố hữu: dữ liệu không có số dư tài khoản, nên mọi "đường đi" là ĐƯỜNG ĐI GIAO DỊCH quan
sát được, không khẳng định tiền ở khoản ra chính là tiền của khoản vào.
"""
