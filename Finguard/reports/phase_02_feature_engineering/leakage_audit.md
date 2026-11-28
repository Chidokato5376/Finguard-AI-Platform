# Leakage Audit — Phase 2

*Phạm vi: 28 đặc trưng đang dùng, 21 đặc trưng Rapid Fund Dispersion (RFD) mới, 14 đặc trưng gốc nghiêm ngặt (`base_strict`). Test set không được đọc ở bất kỳ bước nào của Phase 2; mọi số đo mô hình dùng NỬA ĐẦU val (val-chọn).*

## 1. Định nghĩa "đúng thời điểm" (point-in-time) áp dụng

Đặc trưng của giao dịch tại thời điểm *t* chỉ được dùng giao dịch có thời điểm **nhỏ hơn hẳn t** (cửa sổ nửa mở `[t − W, t)` hoặc toàn bộ quá khứ `(−∞, t)`). Giao dịch **cùng phút** bị loại vì AMLWorld chỉ ghi tới phút và thứ tự trong phút không mang nghĩa thời gian. Giao dịch đang xét được dùng các thuộc tính của chính nó (số tiền, kênh, ngân hàng).

Bảo đảm bằng kiểm thử tự động, chạy cho **mọi** mô-đun trong `src/data/scenarios/` (17 mô-đun):

| Test | Khẳng định |
|---|---|
| `test_nhan_qua_tung_mo_dun` | Thêm 300 giao dịch tương lai → mọi giá trị cũ giữ nguyên đến từng bit |
| `test_khong_phu_thuoc_thu_tu_dong` | Xáo trộn thứ tự dòng → giá trị không đổi |
| `test_stream_khong_chua_nhan` | Đối tượng `Stream` không chứa nhãn hay kiểu hình |
| `test_chuyen_tiep_bo_khoan_nhan_cung_phut`, `test_base_strict_khong_doi_khi_dao_thu_tu_trong_phut` | Dòng cùng phút không thấy nhau |

## 2. Phát hiện chính: 14 đặc trưng gốc phụ thuộc thứ tự dòng cùng phút

`src/data/features.py` và `graph_features.py` tích lũy theo **thứ tự dòng** sau khi sắp ổn định theo thời gian, nên giao dịch cùng phút đứng trước trong file được coi là quá khứ. File AMLWorld gốc **không** sắp theo thời gian (HI-Small 2.418.736 lần lùi giờ, HI-Medium 15.174.709), nên thứ tự trong phút là thứ tự ghi của bộ sinh dữ liệu.

Đo trên HI-Small (`scripts/fa2_same_minute_order.py` → `same_minute_order_hi_small.json`): tính đặc trưng hai lần — thứ tự file và thứ tự trong phút đảo ngược (cả hai đều hợp lệ như nhau về thời gian):

| Đo | Kết quả |
|---|---|
| Dòng có ≥ 1 trong 14 đặc trưng đổi giá trị | **15,3%** tất cả dòng · **54,1%** dòng rửa tiền |
| Đổi nhiều nhất ở dòng rửa tiền | `log_amt_out_prior` 50,9% · `log_amount_ratio` 46,3% · `passthrough_ratio` 46,0% · `log_amt_in_prior` 39,4% |
| GBDT cấu hình M0 trên 18 cột gốc, thứ tự file | AUPRC val-chọn **0,477** · bắt 171/500 |
| Cùng mô hình, thứ tự trong phút đảo ngược | AUPRC **0,228** · bắt 118/500 |

**Diễn giải:** giao dịch rửa tiền trong AMLWorld thường xuất hiện thành cụm cùng phút; thứ tự ghi file trong cụm mang thông tin về nhãn mà một hệ thống thời gian thực không có cách nào biết trước. Đây là **rò rỉ do thứ tự dữ liệu (ordering leakage)**: không phải dùng dữ liệu tương lai theo đồng hồ, nhưng dùng một thứ tự tùy ý do bộ sinh dữ liệu tạo ra. Hệ quả: một phần điểm của bộ 18/28 cột hiện tại (kể cả kết quả vòng 2) **phụ thuộc vào thứ tự file** và có thể không tái hiện trên dữ liệu thật.

**Xử lý trong Phase 2:** mô-đun `base_strict` tính lại 14 đặc trưng này chỉ từ giao dịch có thời điểm < t (và theo USD). Không phụ thuộc thứ tự (đã kiểm thử). Bộ `S28-strict` thay 14 cột gốc bằng bản nghiêm ngặt — xem `feature_comparison.md` cho mức điểm thật.

## 3. Bảng rủi ro từng nhóm đặc trưng

| Nhóm | Rò rỉ thời gian | Rò rỉ thứ tự | Rò rỉ nhãn | Ghi chú |
|---|---|---|---|---|
| 14 đặc trưng gốc tích lũy (`log_n_prior`, `log_gap`, `z_amount`, `log_amount_ratio`, `new_counterparty`, `log_n_distinct_cp`, `log_n_prior_as_cp`, `log_n_distinct_senders`, `log_amt_out_prior`, `log_amt_in_prior`, `log_n_in_prior`, `passthrough_ratio`, `flow_imbalance`, `log_cp_amt_in_prior`) | Không | **CÓ — mức cao** | Không | Thay bằng `bs_*` |
| `amount_norm`, `channel_encoded`, `hour_cos`, `dow` | Không | Không | Không | Kênh: ACH ~87% nhãn dương — đặc tính bộ sinh, không phải rò rỉ |
| 10 cột kịch bản (`mc_*`, `cb_*`, `cy_*`) | Không | Không | Không | Cửa sổ nửa mở, có test |
| 21 cột RFD (`rfi_*`, `rfo_*`, `rrt_*`, `rim_*`) | Không | Không | Không | Cửa sổ nửa mở, có test |
| 14 cột `bs_*` | Không | Không | Không | Có test riêng cho dòng cùng phút |
| `is_fx` | — | — | **Rò rỉ ngược** | Đã loại từ trước (không có trong mọi bộ) |
| Tỷ giá USD | Không | Không | Không | Học chỉ trên train |
| `ent_n_accounts` (accounts.csv, đề xuất ở Phase 1) | **Có thể** | — | Không | **Không triển khai**: file là ảnh chụp tĩnh, có thể chứa tài khoản mở sau t |

## 4. Pass-through và ghép nối dòng tiền

AMLWorld không có số dư tài khoản. Vì vậy:
- `passthrough_ratio`, `flow_imbalance`, `rrt_s_out_in_ratio_w`, `mc_forward_ratio_24h` là **chỉ báo tổng hợp** tiền vào / tiền ra trong một khoảng; **không** khẳng định tiền ra chính là tiền đã vào.
- `rim_s_chain_depth_w` đếm **đường đi giao dịch quan sát được**, không phải đường đi của cùng một đồng tiền. Trên dữ liệu dày, gần như mọi tài khoản đều có thượng nguồn "trung gian" nên chỉ số bão hòa (xem `feature_comparison.md`).
- Ghép nối thật (FIFO / tỷ lệ theo số dư) cần số dư hoặc quy tắc phân bổ dòng tiền → chưa thể làm, ghi là giới hạn.

## 5. Các rủi ro khác đã kiểm

| Rủi ro | Kết quả |
|---|---|
| Phút biên dùng chung giữa train/val và val/test | Có (cả hai bộ) — `validation.split_time_order` báo WARN. Ảnh hưởng nhỏ; không sửa để giữ nguyên các split đã dùng cho mọi checkpoint |
| Chồng lấn mạng lưới giữa split (47% vụ HI-Medium) | Không phải rò rỉ đặc trưng; ảnh hưởng tính độc lập của đánh giá — xử lý ở Phase 3 |
| Chọn đặc trưng bằng test | Không: Phase 2 chỉ đọc train và nửa đầu val |
| Chọn đặc trưng bằng toàn bộ val | Không: nửa sau val (val-báo-cáo) để dành cho Phase 3 |
