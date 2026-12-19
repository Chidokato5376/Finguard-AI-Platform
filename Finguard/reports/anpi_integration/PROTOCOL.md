# Giao thức chấm dự báo mạng lưới ANPI 1.1 (giai đoạn 2)

Viết ngày 20/12/2026, trước khi chạy lát phát triển và lát xác nhận.

## Dữ liệu
- HI-Medium, chỉ phần train và val (tới 15/09/2022 01:24). Tập test không được đọc.
- Hai lát không chung ngân hàng nào: **phát triển** (seed 20261219) và **xác nhận** (seed 20261220). Mỗi lát gồm mọi
  giao dịch có một đầu thuộc nhóm ngân hàng rút ngẫu nhiên, tới khi đủ 100.000 giao dịch trước 09/09.
- Phép thử ngày 19/12 đã dùng một lát khác; lát xác nhận tránh ngân hàng của lát phát triển nhưng có thể trùng một số
  ngân hàng với phép thử đó.
- Không gửi danh sách vụ đã xác nhận cho ANPI, vì FinGuard chưa có vụ nào được duyệt trước các mốc này. Không dùng nhãn
  rửa tiền để thay thế.

## Kỳ dự báo
Lập lúc 00:00 UTC các ngày 09, 10, 11, 12/09/2022, nhìn trước 3 ngày, 50 kịch bản. Mỗi kỳ ANPI chỉ nhận tệp dữ liệu tới
đúng lúc lập.

## Hai danh sách và mốc so sánh
1. **Cụm sắp mở rộng.** Đúng khi có thành viên chuyển tiếp tiền ra tài khoản ngoài cụm. Xếp hạng ANPI: tỷ lệ kịch bản mà
   cụm mở rộng, bằng nhau thì theo số tài khoản mới trung bình. Mốc: số giao dịch gửi đi của cụm trong 7 ngày qua.
2. **Tài khoản sắp có thêm đối tác.** Đúng khi gửi cho ít nhất 2 tài khoản chưa từng gửi. Xếp hạng ANPI:
   `learned_new_counterparties`. Mốc: số người nhận mới trong 7 ngày qua.

## Quy tắc chốt
- **Trên lát phát triển:** chọn `local_candidates` giữa `as_of` (mặc định của 1.1, beta luôn bằng 0) và `before_pair`
  (bản sửa). Chỉ đổi sang `before_pair` nếu AP trung bình của danh sách cụm cao hơn. Ngoài ra không chỉnh gì khác.
- **Trên lát xác nhận, chạy một lần:** danh sách đạt khi AP trung bình cao hơn mốc **và** hơn mốc ở ít nhất 3/4 kỳ.
- Danh sách không đạt thì web không được xếp theo ANPI: dùng mốc đơn giản và ghi rõ lý do.
- Kỳ hiện tại trên web (13/09 12:00) không chấm được vì dữ liệu kết thúc trước khi hết 3 ngày.

## Sửa đổi
**Sửa đổi 1 — 20/12/2026, sau lát phát triển, TRƯỚC khi chạy lát xác nhận.** Mọi thay đổi dưới đây chỉ dựa vào lát
phát triển.

1. *Danh sách cụm đổi tên và thêm mốc.* Trên lát phát triển, 56/57 lần cụm "mở rộng" là chuyển cho đối tác đã quen. Vì vậy
   danh sách này gọi là **"cụm sắp chuyển tiền ra ngoài"**, không gọi là mạng đang hình thành. Thêm mốc khắt khe hơn: số
   lần cụm đã chuyển tiền ra ngoài trong 7 ngày qua. Trên lát phát triển mốc này (AP 0,956) hơn ANPI (0,904).
2. *Danh sách tài khoản thêm mốc* "số ngày từng có đối tác mới" (AP 0,417 trên lát phát triển, cao hơn mốc cũ 0,393).
3. *Mô hình tài khoản.* Bản gốc của 1.1 đạt 0,381, kém cả hai mốc. Đổi: lấy log các đặc trưng, thêm "số ngày có đối tác
   mới" (`feature_set: log_days`), chỉ học từ 2 cửa sổ gần nhất, bỏ cờ mẫu cấu trúc. Trên lát phát triển đạt 0,432, hơn
   cả hai mốc ở 4/4 kỳ. Đã thử khoảng 20 biến thể trên cùng 4 kỳ, nên con số này lạc quan; chỉ lát xác nhận mới tính.
4. *`local_candidates`:* hai lựa chọn cho kết quả giống hệt nhau (beta vẫn bằng 0 sau khi sửa lỗi), nên giữ `as_of`.
5. *Điều kiện đạt chặt hơn:* phải hơn **từng** mốc, cả ở AP trung bình lẫn ở ít nhất 3/4 kỳ. Không đạt thì web xếp theo
   mốc có AP trung bình cao nhất trên lát xác nhận.
