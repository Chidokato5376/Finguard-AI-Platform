# Phase 9 — train lại GBDT M2s theo thời gian (ghi ngày 15/12/2026, TRƯỚC khi có kết quả)

Cấu hình giữ nguyên: HistGradientBoosting, 200 cây, cân bằng lớp, không dừng sớm, 42 đặc trưng M2s. Không dò tham số.
Không đọc nhãn tập test của HI-Medium hay LI-Medium. ANPI không tham gia đặc trưng và điểm.

## A. Học theo thời gian (HI-Medium, train + val, rolling)
Khối đánh giá: E1 = 09/09, E2 = 10–11/09, E3 = 12/09, E4 = 13/09, E5 = 14/09 đến hết val.
- co_dinh: học một lần với dữ liệu trước 09/09.
- mo_rong: trước mỗi khối, học lại với toàn bộ dữ liệu trước khối.
- cua_so_5n: trước mỗi khối, học lại chỉ với 5 ngày gần nhất.
- *_tre2n: như trên nhưng nhãn chỉ có sau 2 ngày (bỏ 2 ngày cuối khỏi dữ liệu học).

**Phép so chính:** mo_rong − co_dinh, PR-AUC trung bình đều E2–E5, seed 1–3, KTC 95% bootstrap theo tài khoản gửi.
Kết luận "train lại có ích" chỉ khi KTC nằm hẳn trên 0. Phép so phụ: cửa sổ 5 ngày; trễ nhãn 2 ngày.

## B. Học thêm val-chọn, chấm val-báo-cáo
So với mô hình web (chỉ học train) cùng seed, để đối chiếu với con số 0,537 đã công bố. Nhãn giả định có ngay (cận lạc quan).

## C. Kiểm chứng trên LI-Medium (chưa từng dùng)
Học trên LI-train, chấm LI-val: M2s và M0s; thêm M2s học từ HI-Medium chấm thẳng LI-val (không học lại).
Tập test LI-Medium để dành. Tỷ lệ rửa tiền khác HI-Medium nên không so trực tiếp PR-AUC giữa hai bộ.

## Giới hạn biết trước
- Tỷ giá quy USD dựng từ toàn bộ train, nên các khối trước 12/09 dùng tỷ giá có lẫn vài ngày sau.
- HI-Medium chỉ 16 ngày: không kết luận được về thay đổi qua nhiều tuần.
- val đã được dùng ở các thí nghiệm trước; phần A và B là kiểm định phát triển, không phải test độc lập.

## Sửa lỗi trước khi có kết quả nào
Lần chạy đầu dừng ở bước dựng ma trận. Sửa: danh sách 42 / 28 cột lấy từ file lưu cùng điểm Phase 8 thay vì từ gói web. Cách so không đổi.
