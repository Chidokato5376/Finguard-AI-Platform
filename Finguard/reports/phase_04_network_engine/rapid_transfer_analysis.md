# Rapid Transfer & Multi-layer Analysis — Phase 4, Tasks 4–5

*Mã: `src/network/detect.py` (`relay_links`, `relay_patterns`, `chain_patterns`, `gather_scatter_patterns`). Số liệu: `phase4_<bộ>.json`, `subgraph_catalog_<bộ>.csv.gz`.*

## 1. Liên kết "nhận rồi chuyển" (Source → Intermediary → Destination)

Mỗi khoản **ra** của tài khoản *m* được ghép với khoản **vào** gần nhất **trước nó** (nhỏ hơn hẳn, bỏ cùng phút) trong `relay.max_hold_hours` = 72 giờ (`pandas.merge_asof`, vectơ hóa). Mỗi liên kết ghi:

| Trường | Ý nghĩa |
|---|---|
| `source`, `node`, `destination` | Nguồn → trung gian → đích |
| `hold_hours` | Thời gian giữa khoản vào và khoản ra (*time between inflow and outflow*) |
| `amount_ratio` | USD ra / USD vào (*amount similarity*) |
| `n_links`, số khoản ra trên mỗi khoản vào | *number of onward transfers* |
| `repeated_source_destination_pairs` | Cặp nguồn–đích lặp lại qua cùng trung gian (*repeated transfer patterns*) |

> **Không khẳng định tiền ra chính là tiền vào.** Dữ liệu không có số dư; ghép "khoản vào gần nhất trước đó" là quy ước nối **đường đi giao dịch**. Một khoản vào có thể được ghép với nhiều khoản ra, và có thể có khoản vào khác (ngoài cửa sổ) là nguồn thật.

## 2. RELAY — tài khoản trung gian (≥ `min_links` = 2 liên kết)

| HI-Medium val | Thuần cấu trúc (72 h) | **Neo vào cảnh báo** |
|---|---|---|
| Số mạng con | 292.434 | **4.406** |
| Có ≥ 1 GD rửa tiền | 0,64% | **36,2%** |
| Gấp ngẫu nhiên (cùng kích thước) | **0,56× (kém hơn ngẫu nhiên)** | **31,4×** |
| Kiểu hình đa số thuộc nhóm có trung gian* | — | 64% |
| Bao phủ vụ có trung gian (506 vụ ≥ 2 GD trong val) | — | **86%** |
| GD rửa tiền chưa bị cảnh báo tìm thêm được | — | 95 |

\* GATHER-SCATTER, SCATTER-GATHER, STACK, CYCLE, RANDOM.

Với cửa sổ 24 h, mẫu thuần cấu trúc cũng chỉ đạt 0,55× ngẫu nhiên. Trong một đồ thị dày (2,3 triệu liên kết nhận→chuyển trong 2,5 ngày), "nhận rồi chuyển" là hành vi bình thường của rất nhiều tài khoản.

**Bằng chứng trong mạng con RELAY (neo, HI-Medium), trung vị theo nhóm:**

| | Có rửa tiền | Không |
|---|---|---|
| Thời gian giữ tiền | 8,5 giờ | 10,4 giờ |
| USD ra / USD vào | **0,57** | 0,88 |
| Số liên kết | 8 | 5 |
| Có cặp nguồn–đích lặp lại | 94% | 95% |

Mạng con có rửa tiền giữ tiền ngắn hơn một chút, nhiều liên kết hơn, và **chuyển đi ít hơn số đã nhận** (tỷ lệ 0,57: tiền bị tách ra nhiều hướng). Cặp lặp lại không phân biệt được hai nhóm.

## 3. CHAIN — chuỗi nhiều tầng (*multi-layer paths*)

Từ mỗi giao dịch hạt giống (14.386 giao dịch bị mô hình M2s cảnh báo, tức top 0,319%), mở rộng **hai chiều** theo liên kết nhận→chuyển:
- Tối đa `max_depth` = 4 bước tính từ hạt giống về mỗi phía, nên chuỗi dài nhất có thể tới 8 bước.
- Tối đa `max_nodes` = 60 tài khoản; vượt quá thì dừng mở rộng và đánh dấu `truncated`.
- Chỉ giữ chuỗi có ≥ `min_layers` = 2 tài khoản trung gian nối tiếp.
- Số tầng = độ dài đường đi dài nhất trong mạng con, tính bằng quy hoạch động theo thời gian.

| HI-Medium val | Giá trị |
|---|---|
| Số mạng con | 3.567 (0,3% bị cắt do giới hạn node) |
| Có ≥ 1 GD rửa tiền | 31,8% (gấp **15,5×** ngẫu nhiên) |
| Kiểu hình đa số thuộc nhóm nhiều tầng | 61% |
| Bao phủ vụ có trung gian (506 vụ) | **79%** |
| GD rửa tiền chưa bị cảnh báo tìm thêm được | 59 |

**Chuỗi càng nhiều tầng, càng có khả năng là rửa tiền:**

| Số tầng trung gian | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| Số mạng con | 1.693 | 1.069 | 642 | 123 | 31 | 7 |
| Có rửa tiền | 26% | 33% | 40% | 43% | **68%** | **71%** |

Ví dụ `CH-A303C05844` (6 tầng, 10 tài khoản, 15 giao dịch, 6 có nhãn rửa tiền kiểu RANDOM): một khoản Cheque 2.491 USD lúc 23:56 ngày 13/09, rồi khoảng 16.000 USD qua ACH đi liên tiếp B0014639 → B013600 → B0216360 → B023299 → B0055624 → B001216 → B002 trong 12,5 giờ. Mỗi bước số tiền gần giữ nguyên (16.661 → 16.176 → 15.512 → 16.259 → 15.421 → 16.649 USD).

## 4. GATHER_SCATTER — gom rồi tỏa tại cùng tài khoản

Có cả mẫu FAN_IN và FAN_OUT tại cùng tài khoản, với pha tỏa bắt đầu không quá `max_gap_hours` = 72 giờ sau pha gom. Trên HI-Medium chỉ có **6 mạng con**, cả 6 đều chứa rửa tiền, nhưng chỉ bao phủ **1/156** vụ GATHER-SCATTER. Lý do: vụ GATHER-SCATTER trong AMLWorld kéo dài trung vị 227 giờ (Phase 1), vượt xa hai cửa sổ 72 giờ cộng lại. Các vụ này được RELAY và CHAIN bắt thay. **Đề xuất:** cho phép cửa sổ dài hơn (tới 192 giờ) cho riêng mẫu này, và báo cáo độ nhạy.

## 5. Phạm vi và giới hạn

- *Temporal overlap* (các đợt gom và tỏa chồng lên nhau theo thời gian) được thể hiện qua `start`/`end` của mạng con và `gap_hours` của GATHER_SCATTER. Chưa có thước đo chồng lấn riêng.
- *Potential fund dispersion* được đo bằng số đích, tỷ lệ USD ra / vào và số khoản ra sau mỗi khoản vào, đều là chỉ báo tổng hợp.
- Hạt giống phụ thuộc chất lượng mô hình. Giao dịch rửa tiền không nằm gần bất kỳ cảnh báo nào sẽ không được mở rộng tới.
