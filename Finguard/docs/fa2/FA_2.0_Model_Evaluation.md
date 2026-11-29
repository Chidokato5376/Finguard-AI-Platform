# FinGuard AI 2.0 — Đánh giá mô hình

*Dữ liệu: IBM AMLWorld HI-Medium (giao dịch **mô phỏng** có nhãn). Số liệu gốc nằm trong `reports/phase_08_validation/`:*
- *`test_runs.csv`, `test_summary_5seeds.csv`, `test_typology.csv`, `test_case_level.csv`, `test_results.json`;*
- *`multi_seed_val_runs.csv`, `multi_seed_val_summary.csv`.*

## 1. Quy trình đánh giá

| Bước | Dữ liệu | Dùng để |
|---|---|---|
| Học | train: 01/09 – 12/09/2022, 19,6 triệu GD trong vũ trụ chấm điểm, 21.077 dương | Học GBDT |
| Chọn | val-chọn (nửa đầu val theo thời gian) | Chọn cấu hình (Phase 3), ngưỡng 🔴 / 🟡, trọng số trộn |
| Báo cáo trên val | val-báo-cáo (nửa sau val) | Ablation, nhiều seed |
| **Kiểm định độc lập** | **test: 15/09 01:24 – 16/09/2022, 4.601.640 GD, 4.580 dương** | **Chạy MỘT lần** ngày 29/11/2026 08:47, theo giao thức đăng ký trước |

**Giao thức test** (`reports/phase_08_validation/test_protocol.md`):
- được commit trước khi chạy (commit `70f1300`), có SHA-256 `c4017308…`;
- script kiểm SHA-256 trước khi chạy và ghi `TEST_RUN.lock` sau khi chạy, nên không chạy lại được.

Trước lần này, test **chưa từng** được dùng (Phase 1 kiểm toán). Mọi mô hình và ngưỡng đã chốt trên val. Không có gì được chỉnh sau khi xem kết quả test.

Bộ mô hình:
- **chính:** **M2s**;
- **đối chứng:** M0s và M0 (mô hình web, có rò rỉ thứ tự dòng cùng phút);
- **ablation:** base18s, M0s+RT, M4s.

Mỗi mô hình có **5 seed** {42, 1, 2, 3, 4}. Mọi seed đều được báo cáo; không chọn seed.

## 2. Kết quả trên tập test (Task 1)

### 2.1 Năm seed — trung bình ± độ lệch chuẩn [min; max]

| Mô hình | Cột | AUPRC | ROC-AUC | Precision@1000 | Recall@1000 | F1 🔴 | Recall 🟡 |
|---|---|---|---|---|---|---|---|
| base18s (GBDT only) | 18 | 0,309 ± 0,010 [0,292; 0,318] | 0,983 | 0,704 | 0,154 | 0,337 | 0,626 |
| M0s (+ đặc trưng kịch bản) | 28 | 0,493 ± 0,006 [0,488; 0,504] | 0,985 | 0,929 | 0,203 | 0,519 | 0,654 |
| M0s+RT (+ Rapid Transfer) | 34 | 0,497 ± 0,006 [0,488; 0,501] | 0,986 | 0,943 | 0,206 | 0,520 | 0,647 |
| **M2s (chọn)** | **42** | **0,523 ± 0,005 [0,518; 0,529]** | **0,986** | **0,948** | **0,207** | **0,540** | **0,651** |
| M4s (đầy đủ RFD) | 48 | 0,526 ± 0,004 [0,521; 0,530] | 0,986 | 0,948 | 0,207 | 0,545 | 0,648 |
| M0 (web, có rò rỉ) | 28 | 0,555 ± 0,014 [0,532; 0,569] | 0,986 | 0,977 | 0,213 | 0,578 | 0,647 |

- Tỷ lệ dương trên test là 0,10%, nên AUPRC ngẫu nhiên ≈ 0,001.
- M2s seed 42: AUPRC 0,518, KTC 95% bootstrap [0,504; 0,537].

### 2.2 So sánh có khoảng tin cậy (seed 42, bootstrap ghép cặp 200 vòng)

| So sánh | Δ AUPRC test | KTC 95% | Kết luận |
|---|---|---|---|
| M2s − M0s | **+0,030** | [+0,020; +0,042] | Đặc trưng mạng lưới FAN-IN / FAN-OUT / Intermediary **giúp ích có ý nghĩa** trên dữ liệu chưa từng thấy (val: +0,011) |
| M2s − base18s | +0,226 | [+0,212; +0,241] | Đặc trưng kịch bản + mạng lưới là phần lớn giá trị |
| M2s − M0 | −0,035 | [−0,047; −0,026] | M0 cao hơn nhờ rò rỉ thứ tự dòng cùng phút — hiện tượng này **cũng có** trong test của cùng bộ sinh (xem §4) |

### 2.3 Ngưỡng cảnh báo, ma trận nhầm lẫn (M2s seed 42; ngưỡng cố định từ val-chọn)

| Mức | Cảnh báo | Tỷ lệ | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| 🔴 Chặn ngay (F1 tốt nhất trên val-chọn) | 2.910 | 0,063% | 2.021 | 889 | 2.559 | 4.596.171 | 69,5% | 44,1% | 0,540 | 1,9·10⁻⁴ |
| 🟡 Cần xác minh (recall 70% trên val-chọn) | 11.853 | 0,26% | 2.953 | 8.900 | 1.627 | 4.588.160 | 24,9% | 64,5% | 0,359 | 1,9·10⁻³ |

- **Ngưỡng bị lệch:** mức 🟡 nhắm recall 70% trên val nhưng chỉ đạt **64,5%** trên test, do phân bố điểm thay đổi theo thời gian.
- **Nếu giữ cùng tỷ lệ cảnh báo** như val-chọn thay vì cùng giá trị điểm: recall 🟡 69,6%, recall 🔴 50,9% (precision 52,2%).
- **Khi triển khai** cần theo dõi tỷ lệ cảnh báo và hiệu chỉnh lại ngưỡng định kỳ.

Ở cùng ngưỡng, M0 (web) có precision 🔴 cao hơn hẳn (84,6%), recall tương đương (43,4%).

### 2.4 Theo kiểu hình và theo vụ (M2s seed 42, mức 🟡)

| Kiểu hình | Giao dịch dương | Recall giao dịch | Vụ | Recall theo vụ (≥ 1 giao dịch bị cảnh báo) |
|---|---|---|---|---|
| FAN-OUT | 234 | 94,0% | 109 | 95,4% |
| CYCLE | 248 | 92,3% | 132 | 93,2% |
| RANDOM | 230 | 92,2% | 108 | 93,5% |
| SCATTER-GATHER | 442 | 91,4% | 119 | 94,1% |
| STACK | 519 | 90,2% | 125 | 97,6% |
| GATHER-SCATTER | 562 | 87,7% | 177 | 95,5% |
| FAN-IN | 321 | 83,2% | 124 | 96,0% |
| BIPARTITE | 201 | 81,6% | 73 | 93,2% |
| **UNSPECIFIED** (không thuộc mẫu nào trong file Patterns) | **1.823** | **27,2%** | — | — |
| Mọi vụ có nhãn kiểu hình | | | 967 | **94,9%** |

| Phạm vi vụ | Vụ | M2s | M0s | M0 (web) |
|---|---|---|---|---|
| Trọn trong test (chưa có phần nào xuất hiện lúc học) | 71 | **91,5%** | 91,5% | 85,9% |
| Trải nhiều split (một phần đã xuất hiện ở train / val) | 896 | 95,2% | 95,1% | 95,6% |
| Vụ ≤ 3 giao dịch | 179 | 89,9% | 90,5% | 87,7% |
| Vụ > 20 giao dịch | 131 | 97,7% | 97,7% | 98,5% |

**Đọc kết quả:**
- Ở mức **vụ**, mô hình phát hiện được 95% số vụ có kiểu hình, vì một vụ chỉ cần một giao dịch bị cảnh báo là cán bộ mở được cả mạng lưới.
- Hai điểm yếu lớn:
  - 40% giao dịch dương là UNSPECIFIED, recall chỉ 27%;
  - giao dịch thuộc BIPARTITE và FAN-IN có recall giao dịch thấp hơn.
- Với 71 vụ hoàn toàn mới, bản không rò rỉ (M2s, M0s) **tốt hơn** mô hình web M0. Đây là bằng chứng M0 dựa một phần vào đặc tính của bộ sinh.

### 2.5 Thời gian chấm

GBDT M2s: **2,49 ± 0,07 µs / giao dịch** (5 seed, chấm theo lô 4,6 triệu giao dịch). Đo chi tiết hơn (đơn lẻ, đồ thị, ứng dụng) ở `FA_2.0_Final_Report.md`.

### 2.6 Độ ổn định

| | Độ lệch chuẩn AUPRC qua 5 seed (test) | Khoảng min – max |
|---|---|---|
| M2s | 0,0047 | 0,011 |
| M0 | 0,0143 | 0,037 |

Thứ tự các cấu hình giữ nguyên ở mọi seed: M0 > M4s ≈ M2s > M0s ≈ M0s+RT ≫ base18s. Seed 42 của M2s (0,518) thấp hơn trung bình, nên không có hiện tượng chọn seed may mắn.

## 3. Nhiều seed trên train / val (Task 2) — val-báo-cáo, 5 seed

| Mô hình | AUPRC TB | Độ lệch chuẩn | Min | Max | Precision@1000 | F1 🔴 |
|---|---|---|---|---|---|---|
| base18s | 0,355 | 0,008 | 0,342 | 0,360 | 0,648 | 0,386 |
| M0s | 0,521 | 0,003 | 0,518 | 0,526 | 0,858 | 0,538 |
| M0s ⊕ DRRE R7* | 0,542 | 0,003 | 0,540 | 0,547 | 0,903 | — |
| M0s+RT | 0,517 | 0,006 | 0,509 | 0,524 | 0,861 | 0,538 |
| **M2s** | **0,537** | **0,006** | **0,529** | **0,545** | **0,877** | **0,552** |
| M4s | 0,539 | 0,003 | 0,535 | 0,543 | 0,879 | 0,558 |
| M0 (web) | 0,582 | 0,012 | 0,570 | 0,595 | 0,946 | 0,602 |

\* DRRE R7 chỉ có **một** lần huấn luyện (~20 giờ), nên dao động ở đây chỉ đến từ seed của GBDT. Trọng số trộn chọn trên val-chọn. DRRE học trên cột có rò rỉ nên không đưa vào test.

**Từ val sang test:** M2s 0,537 → 0,523 (−0,014); M0s 0,521 → 0,493 (−0,028); M0 0,582 → 0,555 (−0,027). M2s giảm ít nhất.

## 4. Ablation & độ bền (Task 3)

### 4.1 Ablation trên dữ liệu thật có nhãn (AMLWorld)

| Yêu cầu đặc tả | Cấu hình | Test AUPRC (5 seed) | Val AUPRC (5 seed) |
|---|---|---|---|
| GBDT only | base18s | 0,309 | 0,355 |
| GBDT + new features | M0s (+10 kịch bản) | 0,493 | 0,521 |
| GBDT + Graph features | M2s (+14 mạng lưới) | **0,523** | 0,537 |
| GBDT + DRRE | M0s ⊕ DRRE R7 | không đánh giá (rò rỉ, một lần huấn luyện) | 0,542 |
| Full model | M4s (+20 RFD) | 0,526 | 0,539 |

M4s nhỉnh hơn M2s 0,003 trên test, nằm trong dao động seed. Quy tắc chọn ở Phase 3 (trên val-chọn) đã chọn M2s, và lựa chọn này **không đổi** sau khi xem test.

### 4.2 Độ bền trên dữ liệu MÔ PHỎNG

Xem `FA_2.0_Limitations.md` §3 và `reports/phase_08_validation/robustness_simulated_summary.csv`. Các tham số được thay đổi: số tài khoản nguồn / đích, thời gian giữ tiền, số tầng trung gian, độ phân tán. Phép thử này đo engine mạng lưới, không đo mô hình.

**Phân biệt rõ hai loại kết quả:**
- §2–§4.1: dữ liệu AMLWorld **có nhãn** (do IBM mô phỏng);
- §4.2 và phép thử đầu-cuối: dữ liệu **MÔ PHỎNG** do nhóm sinh (`src/simulation`).

## 5. Kết luận và khuyến nghị

1. **Có kiểm định độc lập phù hợp:** test chạy một lần, đăng ký trước, 5 seed, có KTC.
   - M2s đạt AUPRC test **0,523 ± 0,005**, gấp khoảng 500 lần ngẫu nhiên.
   - Ở mức vụ, M2s phát hiện **94,9%** số vụ có kiểu hình.
2. **Đặc trưng mạng lưới FA 2.0 có giá trị thật:** +0,030 AUPRC test so với M0s, KTC dương.
3. **Mô hình web M0** cao hơn trên AMLWorld nhờ thứ tự dòng cùng phút — thứ không tồn tại khi chạy thời gian thực. Với vụ hoàn toàn mới, M0 kém hơn M2s.
   - **Đã làm:** web chuyển sang M2s ngày 29/11/2026, sau khi Phase 8 hoàn tất (`scripts/build_prototype_bundle.py`, `build_network_bundle.py`).
4. **Điểm yếu còn lại:**
   - UNSPECIFIED (recall 27%);
   - ngưỡng lệch theo thời gian (recall 🟡 70% → 64,5%);
   - chỉ kiểm định trong một bộ sinh dữ liệu.
5. **Đánh giá độc lập tiếp theo:** HI-Large hoặc LI-Medium (cùng bộ sinh, tham số khác); dữ liệu ngân hàng thật đã ẩn danh nếu có.
