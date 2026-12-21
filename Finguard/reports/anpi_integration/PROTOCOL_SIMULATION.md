# Giao thức chấm mô phỏng ANPI (giai đoạn 3 và 4)

Viết ngày 20/12/2026, sau khi chỉnh trên lát phát triển và TRƯỚC khi chạy lát xác nhận `confirm2`.

## Dữ liệu
- HI-Medium, chỉ train và val. Tập test không được đọc. Bốn kỳ: 00:00 UTC ngày 09, 10, 11, 12/09/2022.
- `dev` (seed 20261219): đã dùng để chỉnh mô hình. `confirm2` (seed 20261221): chưa từng xem, không chung ngân hàng nào với
  `dev` và với `confirm` của giai đoạn 2.
- Hai lát khác ngân hàng nhưng **cùng những ngày lịch đó**. Vì vậy `confirm2` kiểm tra được với ngân hàng khác, không kiểm tra
  được với thời gian khác.

## Mô hình đã chốt
`anpi/aml/netsim_calendar.py`, thiết lập mặc định: `kappa 0.1, kappa_level 1, kappa_copy 0.5, new_days 3, sd_volume 0.12,
sd_new 0.12, sd_amount 0.10`. 100 kịch bản mỗi kỳ. Đã thử khoảng 15 biến thể trên `dev`. Ba độ lệch `sd_*` được chọn để
khoảng dự báo đủ rộng trên `dev`, không ước lượng từ dữ liệu.

Điều đã biết trước khi chốt: trong HI-Medium, số giao dịch của từng tài khoản gần như giống hệt giữa các ngày cùng loại (tương quan
1,00), và số cặp mới mỗi ngày gần như không đổi (khoảng 500). Đây là đặc điểm của bộ sinh dữ liệu. Dữ liệu ngân hàng thật
biến động hơn, nên mức đúng ở đây không suy ra cho dữ liệu thật.

## Giai đoạn 4: con số toàn mạng
Sáu thống kê, 4 kỳ, nhìn trước 1 và 3 ngày. Đạt khi đủ cả ba:
1. Khoảng 80% chứa giá trị thật ở 70–90% số lần.
2. Số cặp mới (nhìn trước 3 ngày): sai lệch tuyệt đối trung bình của trung vị không quá 10%.
3. Hơn cách phát lại dữ liệu cũ: điểm năng lượng trung bình thấp hơn, và thấp hơn ở ít nhất 75% số lần.

Báo cáo thêm, không tính vào điều kiện: cách chép lại đúng các ngày đó của tuần trước. Đạt thì web chỉ hiện hai con số dễ hiểu (số
giao dịch, số cặp mới) kèm khoảng; không đạt thì không hiện.

## Giai đoạn 3: phong toả một tài khoản
Không ai quan sát được tương lai của tài khoản bị phong toả. Phần chấm được: số giao dịch tài khoản đó đã thật sự gửi cho
đối tác cũ trong 3 ngày, tức số sẽ bị chặn nếu không ai đổi cách gửi tiền. Xét mọi tài khoản có gửi trong 7 ngày trước.
1. **Con số chính:** ANPI phải có sai số tuyệt đối trung bình thấp hơn **từng** cách đơn giản (3 ngày vừa qua; 7 ngày chia đều;
   đúng các ngày đó tuần trước), cả ở trung bình lẫn ở ít nhất 3/4 kỳ. Không đạt thì web dùng cách đơn giản tốt nhất. Trên
   `dev`, cách "tuần trước" hơn ANPI (0,23 so với 0,40), nên nhiều khả năng điều kiện này không đạt.
2. **Khoảng dao động** (10–90% số kịch bản): dùng được khi chứa số thật ở ít nhất 80% tài khoản.
3. **Điều kiện của kế hoạch, áp dụng cho từng tài khoản:** chỉ nói tác động là rõ khi số giao dịch bị chặn lớn hơn một độ lệch
   chuẩn của số giao dịch mà các đối tác nhận được giữa các kịch bản. Không thì web ghi "không phân biệt được với dao động".

Mô phỏng không có dây chuyền sang tài khoản thứ ba: tài liệu ANPI cho biết khoảng 92% dấu hiệu "chuyển tiếp" là trùng hợp, nên
không đủ căn cứ để tính.

`confirm2` chạy một lần. Kết quả giữ nguyên dù đạt hay không.
