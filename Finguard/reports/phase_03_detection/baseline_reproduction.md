# Baseline Reproduction — Phase 3, Task 1

*`scripts/phase3_benchmark.py fit` (28/11/2026). Không đọc tập test.*

## 1. Cấu hình M0 (GBDT 28 hiện tại)

| Mục | Giá trị |
|---|---|
| Thuật toán | `sklearn.ensemble.HistGradientBoostingClassifier` (scikit-learn 1.4.2) |
| Tham số | `max_iter=200`, `learning_rate=0.1`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `max_bins=255`, `class_weight='balanced'`, `early_stopping=False`, `random_state=42` |
| Đầu vào | 28 cột: 18 gốc (`amount_norm, channel_encoded, log_n_prior, log_gap, z_amount, log_amount_ratio, new_counterparty, log_n_distinct_cp, log_n_prior_as_cp, log_n_distinct_senders, hour_cos, dow, log_amt_out_prior, log_amt_in_prior, log_n_in_prior, passthrough_ratio, flow_imbalance, log_cp_amt_in_prior`) + 10 kịch bản (`mc_*` 4, `cb_*` 3, `cy_*` 3) |
| Nhãn | `Is Laundering` (cấp giao dịch) |
| Dữ liệu học | Train, chỉ dòng trong vũ trụ chấm điểm (bỏ Wire, Reinvestment) |

## 2. Kết quả tái lập

| | HI-Medium | HI-Small |
|---|---|---|
| Dòng học (dương) | 19.620.681 (21.077) | 2.956.734 (2.856) |
| Thời gian học | 168,6 s | 21,9 s |
| Thời gian chấm toàn val | 13,0 s cho 4.783.687 dòng (**2,7 µs/giao dịch**, ~370.000 GD/s) | 2,1 s cho 761.585 dòng (2,7 µs/GD) |
| Lệch tối đa so với điểm đã lưu ở vòng 2 | **2,98·10⁻⁸** | 2,98·10⁻⁸ |
| AUPRC toàn val (tái lập) | **0,59424** | 0,57350 |
| AUPRC toàn val (điểm lưu vòng 2) | 0,59423 | 0,57350 |
| AUPRC công bố vòng 2 | 0,5942 | — |

**Kết luận: tái lập thành công.** Sai khác 3·10⁻⁸ là sai số dấu phẩy động float32; AUPRC khớp tới chữ số thứ 4.

## 3. M0 trên giao thức mới (val chia đôi theo thời gian)

Từ Phase 3, mọi lựa chọn (ngưỡng, trọng số trộn, cấu hình) dùng **val-chọn** (nửa đầu), mọi con số báo cáo lấy từ **val-báo-cáo** (nửa sau).

| | HI-Medium val-chọn | HI-Medium val-báo-cáo | HI-Small val-chọn | HI-Small val-báo-cáo |
|---|---|---|---|---|
| Dòng (dương) | 2.301.772 (2.927) | 2.301.773 (2.562) | 366.543 (348) | 366.543 (412) |
| Thời gian | 12/09 14:19 → 13/09 20:16 | 13/09 20:16 → 15/09 01:24 | 07/09 14:52 → 08/09 09:41 | 08/09 09:41 → 09/09 03:14 |
| AUPRC | 0,6121 | **0,5747** | 0,5674 | **0,5800** |

### Ma trận nhầm lẫn M0 tại ngưỡng chọn trên val-chọn, đo trên val-báo-cáo HI-Medium

| Ngưỡng | Cảnh báo (tỷ lệ) | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| 🔴 Chặn ngay (F1 tốt nhất trên val-chọn) | 1.391 (0,060%) | 1.179 | 212 | 1.383 | 2.298.999 | 84,8% | 46,0% | 0,597 | 9,2·10⁻⁵ |
| 🟡 Cần xác minh (recall 70% trên val-chọn) | 6.692 (0,291%) | 1.744 | 4.948 | 818 | 2.294.263 | 26,1% | 68,1% | 0,377 | 2,2·10⁻³ |

Ngưỡng chọn ở nửa này và đo ở nửa kia cho kết quả rất gần con số công bố ở vòng 2 (🔴 79,5% / 51,2%; 🟡 26,2% / 70,0%). Như vậy các ngưỡng đó ổn định qua thời gian.

## 4. Lưu ý

- Như Phase 2 đã chỉ ra, M0 chứa 14 cột phụ thuộc thứ tự dòng cùng phút. Bản không phụ thuộc thứ tự (M0s) đạt AUPRC val-báo-cáo **0,5256** trên HI-Medium (−0,049 [−0,063; −0,035]) và **0,4950** trên HI-Small (−0,085 [−0,119; −0,053]).
- Chỉ một seed. GBDT không dừng sớm nên kết quả gần như tất định; biến động theo seed sẽ đo ở Phase 8.
