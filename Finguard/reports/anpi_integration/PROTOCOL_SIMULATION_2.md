# Giao thức vòng hai: chạy lặp lại phần mô phỏng

Viết đêm 20/12/2026, sau khi đã biết kết quả `confirm2` và TRƯỚC khi mở hai lát `confirm3`, `li`.

## Vì sao có vòng hai
1. Giai đoạn 4 trượt sát nút (cặp mới lệch 10,55%, giới hạn 10%). Cần biết đó là may rủi của một lát hay là mức sai thật của mô hình.
2. Gói phong toả trên web lập lúc 12:00 nhưng cho mô hình chỉ học tới 00:00. Cách này chọn sau khi chấm `confirm2`, chưa kiểm định.

## Mô hình KHÔNG đổi
Giữ nguyên `netsim_calendar` và mọi thiết lập của vòng một. Đã thử trên ba lát đã dùng (`dev`, `confirm`, `confirm2`): 9 cách lấy trung bình số
cặp mới và 5 mức ước lượng xu hướng. Cách đang dùng sai 8,6%, cách tốt nhất 7,6% và vẫn trượt trên `confirm2` (11,2%), nên không đổi.

## Dữ liệu
- `confirm3` (seed 20261222): HI-Medium, không chung ngân hàng với ba lát trước.
- `li` (seed 20261223): LI-Medium, bộ dữ liệu khác, chỉ train và val. Tập test của LI-Medium không được đọc.
- Cả hai vẫn nằm trong cùng những ngày lịch 01–15/09/2022.

## A. Con số toàn mạng
Chấm đúng ba điều kiện của `PROTOCOL_SIMULATION.md` trên từng lát. **Kết luận "không đạt" của vòng một giữ nguyên dù vòng hai ra sao**, và web không
hiện dự báo toàn mạng. Vòng hai chỉ dùng để mô tả mức sai, và báo cáo cả ba lát `confirm2`, `confirm3`, `li`, không bỏ lát nào.

## B. Kịch bản phong toả lập lúc 12:00
Ba kỳ 12:00 ngày 09, 10, 11/09. Nhóm được chấm: tài khoản vừa gửi cho một đối tác mới trong 3 giờ trước lúc lập, gần giống nhóm bị cảnh báo
của web. Gộp hai lát:
1. Khoảng của cách "học tới 00:00" chứa số thật ở ít nhất 80% tài khoản. Không đạt thì web bỏ khoảng này.
2. Cách "học tới 00:00" có điểm khoảng (bề rộng + 10 lần phần lệch ra ngoài) thấp hơn cách "học tới lúc lập" ở ít nhất 4/6 kỳ. Không đạt thì web
   quay lại học tới lúc lập.
3. Con số chính "đúng các ngày đó tuần trước" có sai số trung bình thấp nhất. Không đạt thì ghi rõ trên web.

Báo cáo thêm: tỷ lệ chứa đúng chỉ tính tài khoản có gửi trong kỳ, và số tài khoản này. Trên `dev` nhóm chấm rất nhỏ, vì phần lớn tài khoản vừa mở đối tác
mới là tài khoản lần đầu xuất hiện và không gửi lại.

Mỗi lát chạy một lần, giữ nguyên kết quả.
