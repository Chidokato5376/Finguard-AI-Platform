# SHAP Analysis — Phase 3, Task 6

*`scripts/phase3_benchmark.py shap`. Phương pháp: `shap.TreeExplainer` 0.49.1 trên GBDT được chọn. Mẫu: val-báo-cáo, gồm **toàn bộ** dương (HI-Medium 2.562; HI-Small 412) và 20.000 âm chọn ngẫu nhiên với seed 42. Đơn vị: log-odds. Kiểm tra cộng tính (giá trị nền + ΣSHAP = đầu ra của mô hình): sai số lớn nhất **3,2·10⁻¹⁴** (HI-Medium), 2,9·10⁻¹⁴ (HI-Small). Bảng đầy đủ: `shap_global_<bộ>_<mô hình>.csv`.*

> SHAP cho biết đặc trưng nào **đẩy điểm của mô hình** lên hay xuống. SHAP **không** phải bằng chứng pháp lý và **không** phải kết luận rằng giao dịch là rửa tiền.

## 1. Tầm quan trọng toàn cục — HI-Medium, M2s (42 cột, giá trị nền −5,99)

| # | Đặc trưng | Diễn giải | mean \|SHAP\| | SHAP TB ở GD rửa tiền | SHAP TB ở GD bình thường |
|---|---|---|---|---|---|
| 1 | `channel_encoded` | Kênh thanh toán | **1,067** | +3,59 | −0,02 |
| 2 | `bs_new_counterparty` | Lần đầu chuyển cho người nhận này | **0,747** | +2,11 | −0,39 |
| 3 | `rim_s_log_n_in_from_intermediary_w` | Số khoản vào của người gửi đến từ tài khoản trung gian (7 ngày) | 0,413 | +0,17 | −0,02 |
| 4 | `cb_log_amount_usd` | Số tiền quy USD | 0,396 | +0,97 | −0,01 |
| 5 | `bs_log_n_prior_as_cp` | Số lần người nhận đã nhận tiền trước đó | 0,270 | +0,02 | −0,28 |
| 6 | `cb_log_n_banks_7d` | Số ngân hàng đích trong 7 ngày | 0,266 | +0,11 | −0,00 |
| 7 | `bs_log_amt_out_prior` | Tổng tiền người gửi đã chuyển đi | 0,259 | +0,19 | +0,06 |
| 8 | `bs_log_gap` | Thời gian từ khoản chi trước | 0,227 | +0,53 | +0,01 |
| 9 | `bs_log_n_prior` | Số giao dịch trước của người gửi | 0,224 | +0,11 | +0,02 |
| 10 | `rfo_s_dst_diversity_w` | Độ đa dạng đích (7 ngày) | 0,185 | +0,07 | −0,12 |
| 11 | `mc_log_age_days_cap3` | Tuổi tài khoản (chặn 3 ngày) | 0,182 | +0,50 | +0,14 |
| 12 | `bs_log_n_distinct_cp` | Số người nhận khác nhau | 0,162 | +0,07 | +0,01 |

Ba trong 12 đặc trưng mạnh nhất là đặc trưng RFD mới của Phase 2: `rim_s_log_n_in_from_intermediary_w` (hạng 3), `rfo_s_dst_diversity_w` (hạng 10) và `rfo_s_log_n_dst_w` (hạng 15).

## 2. So sánh giao dịch rửa tiền và bình thường

- **Kênh** và **người nhận mới** là hai yếu tố tách lớp mạnh nhất: ở giao dịch rửa tiền, SHAP trung bình là +3,6 và +2,1 log-odds; ở giao dịch bình thường gần 0 hoặc âm. Kênh mạnh vì ACH chiếm khoảng 87% nhãn dương trong AMLWorld. Đây là đặc tính của bộ sinh dữ liệu, cần cảnh giác khi suy rộng ra ngân hàng thật.
- **Số tiền quy USD** đẩy điểm lên rõ ở giao dịch rửa tiền (+0,97).
- **Mạng trung gian**: `rim_s_log_n_in_from_intermediary_w` có |SHAP| trung bình lớn (0,41) nhưng giá trị trung bình theo lớp nhỏ (+0,17 / −0,02). Tức là đặc trưng này đẩy điểm theo cả hai chiều tùy giao dịch, chứ không đơn thuần "càng cao càng nghi".
- **Người nhận đã nhận nhiều lần** (`bs_log_n_prior_as_cp`) chủ yếu **kéo điểm xuống** ở giao dịch bình thường (−0,28): người nhận quen thuộc là dấu hiệu an toàn.

## 3. HI-Small — M1s (34 cột)

Thứ tự gần giống HI-Medium: `channel_encoded` (0,663), `bs_new_counterparty` (0,614), `cb_log_amount_usd` (0,482), `cb_log_n_banks_7d` (0,335), `bs_log_n_distinct_cp` (0,269), `bs_log_n_prior_as_cp` (0,258), `rrt_s_log_hold_first_min_w` (0,252, đặc trưng mới về thời gian giữ tiền).

## 4. Giải thích cục bộ trên web

Trang *Explainable AI* và tab *Giải thích AI* trong hồ sơ vụ việc đã dùng cùng phương pháp (TreeExplainer trên GBDT đang triển khai, giá trị đặc trưng đổi về đơn vị đời thường). Khi web chuyển sang mô hình mới (Phase 8 / product integration), cần cập nhật `FEATURE_LABELS` cho các cột `bs_*` và RFD. Bảng diễn giải tiếng Việt đã có trong `reports/phase_02_feature_engineering/feature_dictionary.csv`.

## 5. Hạn chế

- SHAP chỉ giải thích phần GBDT. Nếu dùng trộn với DRRE (M3/M4), phần DRRE không được giải thích bằng SHAP.
- Các đặc trưng tương quan cao (ví dụ `rfo_s_log_n_dst_w` ~ `cb_log_n_banks_7d`, ρ = 0,998) chia nhau giá trị SHAP. Vì vậy không nên đọc từng cột riêng lẻ như "nguyên nhân".
