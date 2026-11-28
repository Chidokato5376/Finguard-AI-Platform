# Network Pattern Catalog — Phase 4 (Tasks 5–6) & Tổng kết

*Engine: `src/network/` · cấu hình `config/fa2_network.yaml` · chạy `python -X utf8 scripts/phase4_network.py --dataset HI-Medium` · danh mục đầy đủ `subgraph_catalog_<bộ>.csv.gz` (HI-Medium: 11.129 mạng con; HI-Small: 1.420).*

## 1. Tóm tắt Phase 4

1. Engine dựng **đồ thị có hướng theo thời gian** cho 4,69 triệu giao dịch HI-Medium val trong 14 s. Phát hiện 5 loại mẫu trong 46 s, dùng khoảng 4,2 GB RAM.
2. **Quy tắc thuần cấu trúc không đủ trên AMLWorld**: FAN_OUT và RELAY thuần cấu trúc sinh 29.000–292.000 mạng con và **kém hơn chọn ngẫu nhiên**. FAN_IN chỉ gấp khoảng 4 lần ngẫu nhiên.
3. **Neo vào cảnh báo của mô hình** (mặc định) biến các mẫu cấu trúc thành bằng chứng có giá trị:
   - FAN_OUT 77,5% mạng con chứa rửa tiền (38,8× ngẫu nhiên), RELAY 36,2% (31,4×), CHAIN 31,8% (15,5×).
   - RELAY chạm tới 86% và CHAIN chạm tới 79% số vụ rửa tiền có tài khoản trung gian.
4. **Chỉ báo rủi ro mạng lưới** (noisy-OR top-5): AUPRC 0,72 ở cấp mạng con (cấu trúc: 0,17); 50/50 mạng con đứng đầu chứa rửa tiền thật.
5. **Giới hạn trung thực**: mở rộng mạng con tìm thêm **235** giao dịch rửa tiền mà mô hình **không** cảnh báo, khoảng 13% trong 1.778 giao dịch bị bỏ sót. Giá trị chính của engine là **gom cảnh báo thành mạng lưới có cấu trúc, có bằng chứng và có thứ tự ưu tiên**, chưa phải tăng mạnh độ phủ.

## 2. Danh mục mẫu

| Mã | Mẫu | Tiền tố ID | Vai trò tài khoản | Số đo bằng chứng chính | Tham số |
|---|---|---|---|---|---|
| FAN_IN | Nhiều nguồn → một tài khoản | `FI-` | collector, source | số nguồn, số GD, USD, HHI theo nguồn, độ dài đợt gom | `fan_in.*` |
| FAN_OUT | Một tài khoản → nhiều đích | `FO-` | disperser, destination | số đích, USD, HHI, chỉ báo chia nhỏ | `fan_out.*` |
| RELAY | Nguồn → trung gian → đích (≥ 2 lần) | `RL-` | source, intermediary, destination | số liên kết, nguồn, đích, thời gian giữ tiền, USD ra/vào, cặp lặp lại | `relay.*` |
| GATHER_SCATTER | Gom rồi tỏa tại cùng tài khoản | `GS-` | source, intermediary, destination | số nguồn, số đích, USD vào/ra, khoảng cách hai pha | `gather_scatter.*` |
| CHAIN | Chuỗi nhiều tầng | `CH-` | source, intermediary, destination | số tầng, số tài khoản, cắt do giới hạn, USD | `chain.*` |

Ánh xạ sang yêu cầu đặc tả: *single intermediary* = RELAY; *multiple intermediary accounts / multi-layer paths* = CHAIN (≥ 2 tầng); *fan-in followed by fan-out* = GATHER_SCATTER (và RELAY nhiều nguồn, nhiều đích); *repeated transfer patterns* = `repeated_source_destination_pairs` trong RELAY.

## 3. Cấu trúc một mạng con (Task 6)

| Trường | Nội dung |
|---|---|
| `id` | **Mã ổn định** = tiền tố loại + 10 ký tự đầu SHA-1 của danh sách khóa giao dịch đã sắp xếp. Không đổi khi chạy lại hay xáo thứ tự dữ liệu; đổi khi tập giao dịch đổi (có test) |
| `type`, `hub` | Loại mẫu, tài khoản trung tâm |
| `roles` | Tài khoản → source / intermediary / destination / collector / disperser |
| `eids` → giao dịch | Thời điểm, gửi, nhận, USD, kênh, điểm mô hình |
| `start`, `end` | Khoảng thời gian của mạng con |
| `metrics` | Bằng chứng theo loại mẫu (bảng §2) |
| `nri_model`, `max_edge_prob` | Bằng chứng mô hình (xem `network_risk_scoring.md`) |
| `n_laundering_tx`, `dominant_pattern` | **Chỉ để kiểm định**, không hiển thị cho cán bộ như thông tin vận hành |

Mã mạng con dùng để liên kết **Alert → Case** ở Phase 5–6. `cases.py` đã nhận danh sách tài khoản và giao dịch, nên có thể mở hồ sơ trực tiếp từ một mạng con.

## 4. Ví dụ (HI-Medium, val-báo-cáo, `nri_model` cao nhất từng loại)

| ID | Loại | Trung tâm | Bằng chứng | Kiểm định (nhãn) |
|---|---|---|---|---|
| `CH-A303C05844` | CHAIN | B023299_804DBF4A0 | 6 tầng, 10 tài khoản; ~16.000 USD qua 6 tài khoản liên tiếp bằng ACH trong 12,5 giờ, mỗi bước số tiền gần giữ nguyên | 6 GD rửa tiền, RANDOM |
| `CH-FF1BCD9294` | CHAIN | B02310_8003473E0 | 4 tầng, 12 tài khoản, 22 GD, 1,49 triệu USD | 4 GD, CYCLE |
| `RL-C73B0911B9` | RELAY | B009340_804682F80 | 3 nguồn → 4 đích, 6 liên kết, giữ tiền trung vị 3,0 giờ, USD ra/vào 0,56 | 6 GD, GATHER-SCATTER |
| `RL-BF8479653B` | RELAY | B009340_824D54C60 | 1 nguồn → 2 đích, 4 liên kết, giữ tiền 9,8 giờ | 4 GD, CYCLE |
| `FO-7F13A9E780` | FAN_OUT | B0055079_816376E50 | 8 đích, 11 GD trong 23,9 giờ; 224,8 triệu USD, HHI 0,999 | 7 GD, SCATTER-GATHER |
| `FI-216FEEC26F` | FAN_IN | B001827_801027F00 | 5 nguồn, 6 GD trong 16,6 giờ, 43.894 USD, HHI 0,26 | 5 GD, FAN-IN |

Giao dịch chi tiết của từng ví dụ: khóa `examples` trong `phase4_hi_medium.json`.

## 5. Tiêu chí nghiệm thu Phase 4

| Tiêu chí | Kết quả |
|---|---|
| Tạo được đồ thị có hướng | ✅ `TemporalGraph`, 4,69 triệu cạnh trong 14 s |
| Phát hiện được FAN-IN và FAN-OUT | ✅ có cửa sổ và ngưỡng cấu hình được, độ nhạy 2 × 3 cấu hình mỗi loại |
| Có phân tích chuyển tiếp theo thời gian | ✅ liên kết nhận→chuyển, thời gian giữ tiền, USD ra/vào, khoản ra sau khoản vào, cặp lặp lại |
| Trích xuất được mạng lưới đáng ngờ | ✅ 5 loại, vai trò từng tài khoản, mã ổn định |
| Có bằng chứng giao dịch cho mỗi mẫu | ✅ danh sách giao dịch + số đo bằng chứng |
| Có unit tests với mạng mô phỏng biết trước | ✅ `tests/test_network_engine.py`, 14 test (sao FAN-IN/FAN-OUT, chuỗi 2–8 bước, gom-tỏa, cùng phút, ngoài cửa sổ, giới hạn node, mã ổn định, neo cảnh báo, noisy-OR) |
| Không gọi chỉ báo mạng lưới là xác suất | ✅ ghi rõ trong mã, báo cáo và đề xuất hiển thị |
