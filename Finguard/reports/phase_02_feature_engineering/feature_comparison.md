# Feature Comparison — Phase 2 (Task 6)

*Học trên **train** (vũ trụ chấm điểm), đo trên **val-chọn** = nửa đầu val theo thời gian. Nửa sau val và toàn bộ test **không** được đọc. Mô hình sơ bộ: GBDT cấu hình M0 (HistGradientBoosting 200 vòng, `class_weight=balanced`, không dừng sớm, seed 42). Δ AUPRC kèm KTC 95% bootstrap ghép cặp 200 vòng. Một seed — đây là so sánh SƠ BỘ, benchmark đầy đủ thuộc Phase 3. Script: `scripts/fa2_feature_comparison.py`, `fa2_window_sensitivity.py`, `fa2_same_minute_order.py`.*

## 1. Các bộ đặc trưng

| Bộ | Thành phần | Số cột |
|---|---|---|
| **S28** | 28 cột hiện tại (18 gốc + mule_chain, cross_bank_fx, cycle) | 28 |
| **SNEW** | 18 gốc + 21 RFD (thay 10 cột kịch bản bằng RFD) | 39 |
| **SCOMB** | 28 + 21 RFD | 49 |
| **RFD riêng** | 21 RFD | 21 |
| **S28-strict** | S28, thay 14 cột gốc phụ thuộc thứ tự bằng bản `bs_*` nghiêm ngặt | 28 |
| **SCOMB-strict** | S28-strict + 21 RFD | 49 |

## 2. Kết quả chính

### HI-Medium (val-chọn: 2.301.772 dòng, 2.927 dương, tỷ lệ nền 0,127%)

| Bộ | AUPRC | Δ vs S28 [KTC 95%] | Bắt @100 / @500 / @1000 |
|---|---|---|---|
| S28 | **0,6121** | — | 95 / 494 / 965 |
| SNEW | 0,5606 | −0,052 [−0,064; −0,040] | 92 / 484 / 950 |
| **SCOMB** | **0,6240** | **+0,012 [+0,002; +0,024]** | 89 / 487 / 977 |
| RFD riêng | 0,1720 | −0,440 | 69 / 259 / 402 |
| S28-strict | 0,5583 | −0,054 [−0,068; −0,041] | 97 / 490 / 915 |
| SCOMB-strict | 0,5734 | −0,039 [−0,051; −0,026] (so S28-strict: **+0,015**) | 99 / 489 / 915 |

### HI-Small (val-chọn: 366.543 dòng, 348 dương, tỷ lệ nền 0,095%)

| Bộ | AUPRC | Δ vs S28 [KTC 95%] | Bắt @100 / @500 / @1000 |
|---|---|---|---|
| S28 | **0,5674** | — | 99 / 207 / 228 |
| SNEW | 0,5067 | −0,061 [−0,096; −0,036] | 94 / 193 / 220 |
| SCOMB | 0,5472 | −0,020 [−0,043; +0,000] | 98 / 204 / 221 |
| SCOMB, RFD cửa sổ 72 h | 0,5655 | −0,002 [−0,020; +0,017] | 99 / 199 / 233 |
| RFD riêng | 0,0949 (72 h: 0,1752) | −0,47 | 29 / 73 / 101 |
| S28-strict | 0,4531 | −0,114 [−0,153; −0,081] | 89 / 172 / 217 |
| SCOMB-strict | 0,4662 | −0,101 (so S28-strict: +0,013) | 90 / 182 / 217 |

## 3. Diễn giải

1. **RFD giúp trên HI-Medium, không giúp trên HI-Small.** HI-Small chỉ kéo dài ~10 ngày (train 6,6 ngày) nên cửa sổ 7 ngày gần như trùng toàn bộ lịch sử → các cột đếm/tổng RFD gần như trùng cột tích lũy gốc (Spearman 0,999, xem §5). HI-Medium dài ~16 ngày nên cửa sổ 7 ngày mang thông tin khác "toàn bộ quá khứ" → +0,012 AUPRC có ý nghĩa thống kê.
2. **Không thay được 10 cột kịch bản hiện có**: SNEW thua S28 trên cả hai bộ (−0,05/−0,06). mule_chain và cross_bank_fx vẫn là phần đóng góp lớn.
3. **Bỏ rò rỉ thứ tự làm giảm điểm thật sự**: S28 → S28-strict −0,054 (HI-Medium), −0,114 (HI-Small). Đây là phần điểm dựa vào thứ tự ghi file trong cùng phút — con số trung thực hơn cho dữ liệu thật là bản strict. (Lưu ý: bản strict còn đổi tiền tệ sang USD; hai thay đổi chưa được tách riêng.)
4. **Trên nền strict, RFD vẫn bổ sung**: HI-Small +0,013 (0,453 → 0,466); HI-Medium **+0,015** (0,558 → 0,573) — lớn hơn mức +0,012 trên nền S28. Đóng góp chính: `rfi_r_recent_share` (hoán vị 0,015), `rfo_s_dst_diversity_w` (0,006), `rfi_r_src_diversity_w` (0,004). KTC ghép cặp trực tiếp SCOMB-strict vs S28-strict chưa tính (Phase 3).
5. **Nhóm chuyển tiếp & trung gian gần như không có tín hiệu cấp giao dịch**: AUPRC đơn biến ≈ 1–1,8 lần tỷ lệ nền ở mọi cửa sổ (§4); `rim_s_chain_depth_w` bão hòa (trung vị = 4 ở cả lớp dương lẫn âm). Lý do: đồ thị giao dịch AMLWorld dày, gần như mọi tài khoản đều "đứng sau" vài tầng nhận-chuyển. Hai nhóm này có ích hơn ở cấp **mạng con** (Phase 4) — nơi ràng buộc được thêm số tiền, thời gian, và chỉ xét cạnh bị cảnh báo.
6. **Nhóm UNSPECIFIED không được cứu**: recall @1000 của UNSPECIFIED ≈ 0% ở mọi bộ trên HI-Medium.

## 4. Độ nhạy theo cửa sổ (HI-Small, AUPRC đơn biến / tỷ lệ nền, val-chọn)

| Nhóm | 24 h | 72 h | 168 h |
|---|---|---|---|
| FAN-IN (`rfi_*`, 5 cột) | 1,4 | **8,6 – 10,7** | 2,4 – 11,3 |
| FAN-OUT (`rfo_*`, 6 cột) | 2,0 – 2,7 | **8,3 – 9,9** | 4,5 – 10,0 |
| Rapid transfer (`rrt_*`, 7 cột) | 1,1 – 1,8 | 1,2 – 2,4 | 1,0 – 1,8 |
| Intermediary (`rim_*`, 3 cột) | 1,0 – 1,1 | 1,1 | 1,0 – 1,2 |

Chi tiết từng cột: `window_sensitivity_hi_small.csv`. Cửa sổ 72 h cho tín hiệu đơn biến FAN-IN/FAN-OUT tốt nhất trên HI-Small, nhưng GBDT kết hợp vẫn không vượt S28 (−0,002). **Khuyến nghị cho Phase 3:** thử W ∈ {72, 168} giờ trên HI-Medium, chọn bằng val-chọn.

## 5. Tương quan & dư thừa (Spearman, mẫu 300.000 dòng train)

- HI-Medium, |ρ| ≥ 0,9 giữa RFD và 28 cột: 4 cặp — `rfo_s_log_n_out_w`~`log_n_prior` (0,989), `rfo_s_log_n_dst_w`~`cb_log_n_banks_7d` (0,998) và ~`log_n_distinct_cp` (0,963), `rfi_r_log_n_in_w`~`log_n_prior_as_cp` (0,962).
- HI-Small, cửa sổ 168 h: 31 cặp (gồm cả cặp `bs_*` ~ bản gốc, ρ 0,90–1,00 — đúng như mong đợi vì cùng định nghĩa); cửa sổ 72 h chỉ còn 3 cặp.
- `rrt_s_log_hold_last_min_w` ≡ `mc_log_min_since_in` (ρ = 1,0) → **loại khỏi danh sách đề xuất** (trùng hoàn toàn).
- Ma trận đầy đủ: `spearman_rfd_vs_all_<bộ>.csv`.

## 6. Tỷ lệ thiếu / giá trị thay thế & phân phối

Không cột mới nào có NaN. Giá trị thay thế −1 ("chưa có lịch sử"): 4–11% (FAN-IN/FAN-OUT/Rapid transfer, train HI-Small). Trung vị theo lớp và AUPRC đơn biến từng cột: `feature_comparison_<bộ>.csv`.

## 7. Tầm quan trọng sơ bộ (hoán vị trên val-chọn, bộ SCOMB, HI-Medium)

Cột RFD đóng góp nhiều nhất (Δ AUPRC khi xáo): `rfo_s_log_out_usd_w` 0,006 · `rfo_s_dst_diversity_w` 0,006 · `rfo_s_log_n_out_w` 0,005 · `rfi_r_recent_share` 0,005 · `rfi_r_log_n_in_w` 0,005. Mọi cột RFD < 0,01, so với `channel_encoded`, `new_counterparty`, `log_gap` ở mức 0,4–0,5 → RFD là phần bổ sung nhỏ, không phải nguồn tín hiệu chính.

## 8. Khuyến nghị đưa vào Phase 3

| Đề xuất | Lý do |
|---|---|
| **M0 baseline nên có hai bản: S28 và S28-strict** | S28-strict là con số không dựa vào thứ tự file; báo cáo cả hai, chọn bản strict làm chuẩn cho dữ liệu thật |
| M1 = M0 + FAN-IN/FAN-OUT (11 cột `rfi_*`, `rfo_*`) | Phần có tín hiệu; +0,012 trên HI-Medium |
| M2 = M0 + nhóm mạng (`rim_*`, `rrt_*`) | Giữ để ablation, kỳ vọng thấp |
| Bỏ `rrt_s_log_hold_last_min_w` | Trùng `mc_log_min_since_in` |
| Cửa sổ: thử 72 h và 168 h trên HI-Medium | Độ nhạy cửa sổ rõ rệt |
| Chọn cấu hình bằng val-chọn, báo cáo trên val-báo-cáo | Giữ nửa sau val sạch |
