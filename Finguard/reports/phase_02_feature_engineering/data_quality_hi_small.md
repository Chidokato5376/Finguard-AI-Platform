## Chất lượng dữ liệu — HI-Small

### File gốc
`HI-Small_Trans.csv` · 5,078,345 dòng · 2022-09-01 00:00:00 → 2022-09-18 16:18:00 · 20.0 s

| Kiểm tra | Kết quả | Giá trị | Ghi chú |
|---|---|---|---|
| schema | ✅ PASS | 11 | 11 cột đúng thứ tự AMLWorld |
| missing_values | ✅ PASS | (xem JSON) |  |
| transaction_id | ℹ️ INFO | None | Dữ liệu gốc KHÔNG có mã giao dịch — không kiểm được trùng ID |
| duplicate_rows | ⚠️ WARN | 9 | Dòng trùng hoàn toàn (thừa). Không xóa: không phân biệt được với 2 giao dịch giống hệt trong cùng phút |
| invalid_timestamps | ✅ PASS | 0 | định dạng %Y/%m/%d %H:%M |
| invalid_amounts | ✅ PASS | {'non_positive': 0, 'non_finite': 0} |  |
| invalid_bank_ids | ✅ PASS | 0 | mã ngân hàng phải là chữ số |
| invalid_account_ids | ✅ PASS | 0 | số tài khoản phải là hex in hoa |
| invalid_labels | ✅ PASS | 0 | Is Laundering ∈ {0, 1} |
| unknown_payment_formats | ✅ PASS | {} |  |
| unknown_currencies | ✅ PASS | {} |  |
| same_currency_amount_mismatch | ✅ PASS | 0 | cùng loại tiền nhưng số nhận ≠ số trả |
| self_transfers | ℹ️ INFO | 591212 | người gửi = người nhận; giữ lại (cạnh tự vòng) |
| chronological_inversions | ⚠️ WARN | 2418736 | số lần thời điểm giảm so với dòng trước trong file |
| tail_days | ⚠️ WARN | {'days': ['2022-09-11', '2022-09-12', '2022-09-13', '2022-09-14', '2022-09-15', '2022-09-16', '2022-09-17', '2022-09-18'], 'rows': 1108, 'positives': 655} | ngày có < 1% lưu lượng ngày trung vị |

### Dữ liệu đã xử lý
| Split | Dòng | Nhãn dương | Từ | Đến |
|---|---|---|---|---|
| train | 3,554,065 | 2,856 | 2022-09-01 00:00:00 | 2022-09-07 14:52:00 |
| val | 761,585 | 760 | 2022-09-07 14:52:00 | 2022-09-09 03:14:00 |
| test | 761,587 | 906 | 2022-09-09 03:14:00 | 2022-09-10 23:59:00 |
| drift | 1,108 | 655 | 2022-09-11 00:05:00 | 2022-09-18 16:18:00 |

| Kiểm tra | Kết quả | Giá trị | Ghi chú |
|---|---|---|---|
| split_time_order | ⚠️ WARN | {'overlaps': [], 'shared_boundary_minute': ['train/val', 'val/test']} | split sau phải không sớm hơn split trước; phút biên có thể dùng chung |
| positives_in_universe | ✅ PASS | 0 | nhãn dương nằm ngoài vũ trụ chấm điểm |
| reconcile_with_raw | ✅ PASS | {'processed_rows': 5078345, 'raw_rows': 5078345, 'processed_positives': 5177, 'raw_positives': 5177} | train + val + test + drift phải khớp file gốc |
| feature_store_alignment | ✅ PASS | (xem JSON) | mỗi file đặc trưng phải thẳng hàng theo dòng với split |
