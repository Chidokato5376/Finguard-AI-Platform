# Data Quality Report — Phase 2

*Sinh bởi `scripts/fa2_pipeline.py` (module `src/data/validation.py`) ngày 28/11/2026. Mỗi lần chạy pipeline ghi lại `data_quality_<bộ>.md` và `.json`; file này gộp hai lần chạy HI-Small và HI-Medium. Không dòng nào bị sửa hay xóa.*

## Tóm tắt

| Phép kiểm | HI-Small | HI-Medium | Xử lý |
|---|---|---|---|
| Lược đồ 11 cột | ✅ | ✅ | — |
| Giá trị thiếu | ✅ 0 | ✅ 0 | — |
| Mã giao dịch | ℹ️ không có trong dữ liệu gốc | ℹ️ | Không kiểm được trùng ID; ghi là giới hạn |
| Dòng trùng hoàn toàn | ⚠️ 9 | ⚠️ 20 | Giữ nguyên — không phân biệt được với 2 giao dịch giống hệt cùng phút |
| Timestamp không hợp lệ | ✅ 0 | ✅ 0 | — |
| Số tiền ≤ 0 / không hữu hạn | ✅ 0 | ✅ 0 | — |
| Mã ngân hàng / số tài khoản sai định dạng | ✅ 0 | ✅ 0 | — |
| Nhãn ngoài {0, 1} | ✅ 0 | ✅ 0 | — |
| Hình thức thanh toán / tiền tệ lạ | ✅ 0 | ✅ 0 | — |
| Cùng tiền tệ mà số nhận ≠ số trả | ✅ 0 | ✅ 0 | — |
| Tự chuyển (gửi = nhận) | ℹ️ 591.212 | ℹ️ 2.561.860 | Giữ (cạnh tự vòng) |
| Thứ tự thời gian trong file | ⚠️ 2.418.736 lần lùi giờ | ⚠️ 15.174.709 | Pipeline sắp ổn định theo thời gian; **thứ tự trong phút = thứ tự file → xem `leakage_audit.md`** |
| Ngày đuôi (< 1% lưu lượng trung vị) | ⚠️ 8 ngày, 1.108 dòng, 655 dương | ⚠️ 12 ngày, 6.987 dòng, 4.084 dương | Đã tách sang split `drift` |
| Thứ tự giữa các split | ⚠️ phút biên dùng chung | ⚠️ phút biên dùng chung | Giữ nguyên (mọi checkpoint đã dùng các split này) |
| Nhãn dương ngoài vũ trụ chấm điểm | ✅ 0 | ✅ 0 | — |
| Đối chiếu train + val + test + drift với file gốc | ✅ 5.078.345 dòng / 5.177 dương | ✅ 31.898.238 / 35.230 | — |
| Kho đặc trưng thẳng hàng theo dòng | ✅ (16 mô-đun có cột) | ✅ (8 mô-đun) | — |

Kết luận: **không phép kiểm nào FAIL**. Hai cảnh báo có hệ quả thật là (1) thứ tự dòng trong phút — đã xử lý bằng `base_strict`; (2) ngày đuôi — đã được tách từ trước.

---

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

---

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
