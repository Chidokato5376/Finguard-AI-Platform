## Chất lượng dữ liệu — HI-Medium

### File gốc
`HI-Medium_Trans.csv` · 31,898,238 dòng · 2022-09-01 00:00:00 → 2022-09-28 15:58:00 · 231.7 s

| Kiểm tra | Kết quả | Giá trị | Ghi chú |
|---|---|---|---|
| schema | ✅ PASS | 11 | 11 cột đúng thứ tự AMLWorld |
| missing_values | ✅ PASS | (xem JSON) |  |
| transaction_id | ℹ️ INFO | None | Dữ liệu gốc KHÔNG có mã giao dịch — không kiểm được trùng ID |
| duplicate_rows | ⚠️ WARN | 20 | Dòng trùng hoàn toàn (thừa). Không xóa: không phân biệt được với 2 giao dịch giống hệt trong cùng phút |
| invalid_timestamps | ✅ PASS | 0 | định dạng %Y/%m/%d %H:%M |
| invalid_amounts | ✅ PASS | {'non_positive': 0, 'non_finite': 0} |  |
| invalid_bank_ids | ✅ PASS | 0 | mã ngân hàng phải là chữ số |
| invalid_account_ids | ✅ PASS | 0 | số tài khoản phải là hex in hoa |
| invalid_labels | ✅ PASS | 0 | Is Laundering ∈ {0, 1} |
| unknown_payment_formats | ✅ PASS | {} |  |
| unknown_currencies | ✅ PASS | {} |  |
| same_currency_amount_mismatch | ✅ PASS | 0 | cùng loại tiền nhưng số nhận ≠ số trả |
| self_transfers | ℹ️ INFO | 2561860 | người gửi = người nhận; giữ lại (cạnh tự vòng) |
| chronological_inversions | ⚠️ WARN | 15174709 | số lần thời điểm giảm so với dòng trước trong file |
| tail_days | ⚠️ WARN | (xem JSON) | ngày có < 1% lưu lượng ngày trung vị |

### Dữ liệu đã xử lý
| Split | Dòng | Nhãn dương | Từ | Đến |
|---|---|---|---|---|
| train | 22,323,875 | 21,077 | 2022-09-01 00:00:00 | 2022-09-12 14:19:00 |
| val | 4,783,687 | 5,489 | 2022-09-12 14:19:00 | 2022-09-15 01:24:00 |
| test | 4,783,689 | 4,580 | 2022-09-15 01:24:00 | 2022-09-16 23:59:00 |
| drift | 6,987 | 4,084 | 2022-09-17 00:00:00 | 2022-09-28 15:58:00 |

| Kiểm tra | Kết quả | Giá trị | Ghi chú |
|---|---|---|---|
| split_time_order | ⚠️ WARN | {'overlaps': [], 'shared_boundary_minute': ['train/val', 'val/test']} | split sau phải không sớm hơn split trước; phút biên có thể dùng chung |
| positives_in_universe | ✅ PASS | 0 | nhãn dương nằm ngoài vũ trụ chấm điểm |
| reconcile_with_raw | ✅ PASS | {'processed_rows': 31898238, 'raw_rows': 31898238, 'processed_positives': 35230, 'raw_positives': 35230} | train + val + test + drift phải khớp file gốc |
| feature_store_alignment | ✅ PASS | {'modules': ['cycle', 'mule_chain', 'cross_bank_fx', 'rfd_fan_in', 'rfd_fan_out', 'rfd_rapid_transfer', 'rfd_intermediary', 'base_strict'], 'problems': []} | mỗi file đặc trưng phải thẳng hàng theo dòng với split |
