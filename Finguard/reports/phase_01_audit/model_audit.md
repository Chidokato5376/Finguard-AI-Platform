# Model Audit — FinGuard AI (Phase 1)

*Kiểm toán chỉ đọc. Mọi tham số dưới đây đọc trực tiếp từ đối tượng mô hình / checkpoint đã lưu, không lấy từ tài liệu mô tả.*

## 1. Mô hình đang hoạt động trên web

```
Điểm hệ thống = 0,95 × phân vị(GBDT 28) + 0,05 × phân vị(DRRE R7)     (phân vị trên toàn val HI-Medium, vũ trụ chấm điểm)
Xác suất ước tính = hồi quy đẳng trương (isotonic) của nhãn theo điểm hệ thống, học trên val
Mức: 🔴 ≥ 0,99913 (top 0,077%) · 🟡 ≥ 0,99660 (top 0,319%) · 🟢 còn lại
```

| Thành phần | File | Vai trò |
|---|---|---|
| GBDT 28 cột | `prototype/bundle/models/gbdt_28_hi_medium.joblib` | Bộ chấm điểm chính (95%) |
| DRRE R7 | `prototype/bundle/models/drre_r7_hi_medium.pt` | Thành phần phụ (5%) |
| Thang & ngưỡng | `prototype/bundle/reference.npz`, `results.json` | Phân vị, ngưỡng, hiệu chỉnh |
| DRRE R2–R6 | `prototype/bundle/models/drre_r{2..6}*.pt` | Chỉ để tham khảo / so sánh trên trang Data & Checkpoints |

## 2. GBDT

| Mục | Giá trị (đọc từ `get_params()`) |
|---|---|
| Thuật toán | `sklearn.ensemble.HistGradientBoostingClassifier` (scikit-learn 1.4.2) |
| Hyperparameters | `max_iter=200`, `learning_rate=0.1`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `max_bins=255`, `max_depth=None`, `l2_regularization=0.0`, `class_weight='balanced'`, `early_stopping=False`, `loss='log_loss'`, `random_state=42` |
| Số vòng thực tế | `n_iter_ = 200` |
| Đầu vào | 28 cột float32 (xem `feature_audit.csv`); không có cột danh mục khai báo riêng (kênh đi vào dạng mã số `channel_encoded`) |
| Nhãn đích | `label` = cột `Is Laundering` của AMLWorld (giao dịch là rửa tiền) — **nhãn cấp giao dịch** |
| Dữ liệu học | Train HI-Medium, **chỉ các dòng trong vũ trụ chấm điểm** (`eval_universe`, loại kênh `wire`, `reinvestment`) |
| Tái lập | `build_prototype_bundle.py` học lại đúng cấu hình và so với điểm bảng xếp hạng: lệch tối đa **3e-8** → đã tái lập |
| Nhận xét | Không dừng sớm nên kết quả không phụ thuộc seed chia validation nội bộ; không tinh chỉnh siêu tham số (dùng mặc định + 200 vòng) → còn dư địa |

## 3. DRRE v2 (R7)

| Mục | Giá trị (đọc từ checkpoint) |
|---|---|
| Kiến trúc | `arch=v2`: Behavior Memory (GRU, `hidden_dim=64`, `num_slots=4`) + Context-aware Attention + **BiEdge graph encoder** (`graph_arch=edge`, 3 lớp, `graph_hidden_dim=64`, truyền tin hai chiều, cạnh mang đặc trưng) + Concat-fusion MLP (`embedding_dim=128`) + risk engine MLP (`risk_hidden=64`) |
| Đồ thị | `graph_mode=past`: chỉ cạnh trong quá khứ, cửa sổ `graph_lookback_hours=24`, khối `graph_block=2048`, `graph_fanout=10` |
| Đầu vào | 28 cột như GBDT; chuẩn hóa trung bình/độ lệch trong mô hình (học trên train), kênh qua embedding 8 chiều; mỗi nhánh nhận nhóm cột riêng (`BRANCH_OF_*` trong `model_v2.py`) |
| Đầu ra | Logit rủi ro cho từng giao dịch (+ embedding, α, β chỉ để giải thích) |
| Hàm mất mát | `L = L_pred + 0,5·L_contrast + 0,3·L_BCE` — L_pred (dự đoán trạng thái kế tiếp, mạng đích EMA 0,996), L_contrast (InfoNCE, 5 âm, τ = 0,1), L_BCE (`pos_weight = 929,9`) → **lai tự giám sát + có giám sát** |
| Huấn luyện | 4 epoch, batch 32.768, lr 1e-3, `carry_state=True` (trạng thái hành vi nối qua các epoch), không xáo cửa sổ; 19.620.681 / 22.323.875 dòng được tính mất mát |
| Chọn checkpoint | `selection=smoothed` (cửa sổ 3) trên AUPRC **val** → val hơi lạc quan cho DRRE |
| Kích thước | 158.264 tham số (DRRE) + 8.321 (risk engine) |
| Truy nguyên | `run_id 20261115-041708`, commit `c4ac534`, **`git_dirty: true`**, seed 42, có `data_fingerprint` |
| Kết quả | AUPRC val HI-Medium 0,4216 (hạng 3/6); thấp hơn GBDT 28 (0,5942), KTC 95% Δ = [−0,185; −0,161] |
| Giá trị bổ sung | Trộn thứ hạng w = 0,05: +0,018 AUPRC [0,010; 0,027] trên nửa sau val (w chọn ở nửa đầu) |

**Nhận định:** DRRE R7 *đã hoàn thiện như một thành phần phụ*, chưa phải mô hình thay thế GBDT. Chưa có kiểm định nhiều seed. Lý do lệch so với kỳ vọng (ghi chú trong `src/drre/train.py:1071`): trọng số nhãn 0,3 nhỏ hơn hai mất mát tự giám sát — giả thuyết chưa được đo.

## 4. SHAP

| Mục | Hiện trạng |
|---|---|
| Mô hình được giải thích | **Chỉ GBDT 28 cột** (`shap.TreeExplainer`, shap 0.49.1) — DRRE và điểm trộn KHÔNG được giải thích bằng SHAP |
| Cấp độ | Cục bộ (từng giao dịch, trang Explainable AI / Hồ sơ) và toàn cục (|SHAP| trung bình trên 4.000 dòng nền gồm cảnh báo + bình thường, `inference.global_shap`) |
| Đơn vị | log-odds của GBDT |
| Kiểm chứng | Tính cộng: base + ΣSHAP = logit đầu ra, sai số 1e-14 |
| Hạn chế | Vì điểm hệ thống là trộn 95/5 theo phân vị, SHAP giải thích ~95% thứ hạng, không phải toàn bộ; cần ghi rõ trên giao diện (hiện đã ghi "SHAP trên GBDT 28") |
| Mã khác | `core.gbdt_attribution` (phép thử thay bằng trung vị) và `src/explainability/explain.py` (α/β của DRRE v1) — không dùng làm giải thích chính |

## 5. Phân tích mạng lưới (Graph Analysis) trên web

| Bước | Cách làm hiện tại (`prototype/inference.py`) |
|---|---|
| Node | Tài khoản = `ngân hàng_số tài khoản` (`account_id`, `counterparty_id`) |
| Edge | Mỗi giao dịch là một cạnh có hướng (gửi → nhận); thuộc tính: thời điểm, số tiền, tiền tệ, điểm hệ thống, mức, nhãn |
| Phạm vi | Khung 3 giờ + ngữ cảnh ±24 giờ, 2 bước quanh 300 cảnh báo cao nhất (`graph_context.parquet`) |
| Cụm | Thành phần liên thông (vô hướng) của đồ thị CHỈ gồm cạnh 🔴/🟡, giữ cụm ≥ 3 tài khoản → 151 cụm, 708 tài khoản, 641 giao dịch cảnh báo, 81% giao dịch trong cụm có nhãn rửa tiền (chỉ để kiểm chứng) |
| Rủi ro tài khoản | Số giao dịch GỬI bị cảnh báo + điểm cao nhất (không tính phía nhận) |
| Chưa có | Phát hiện FAN-IN / FAN-OUT có tham số, chuỗi nguồn → trung gian → đích theo thời gian, độ sâu nhiều tầng, điểm rủi ro mạng lưới, mã mạng lưới ổn định giữa các lần chạy (mã `NET-xxx` hiện phụ thuộc thứ tự sắp xếp) |

## 6. QAPE

| Mục | Hiện trạng (`src/qape/qubo.py`, `solvers.py`) |
|---|---|
| Hàm mục tiêu | max Σ rᵢ·uᵢ·xᵢ (rᵢ = 100 × xác suất ước tính, uᵢ = độ khẩn, trên web uᵢ = 1) |
| Ràng buộc | Σ cᵢ·xᵢ ≤ B (ngân sách thời gian ca); xᵢ = 1 nếu rᵢ ≥ 90 (bắt buộc xử lý) |
| QUBO | `QuadraticProgramToQubo`, phạt λ₁ = 5 cho ngân sách (biến bù nhị phân), `cost_scale = 10` để hệ số nguyên |
| Thuật toán | Greedy (tỷ lệ giá trị/chi phí), ILP chính xác (PuLP/CBC), Simulated Annealing (dwave-neal), QAOA (Qiskit Aer, p = 2, COBYLA) |
| Kết quả đã đo (web, 20 cảnh báo, 2,5 h) | FIFO 2, Greedy 4, ILP 5, SA 4 vụ thật; QAOA 6 cảnh báo / 16 qubit / ~28 s |
| Vấn đề | (1) Chi phí xử lý cᵢ là **công thức giả định** (8 phút + phụ trội), không phải số đo; (2) đơn vị là cảnh báo, chưa phải hồ sơ; chưa có năng lực từng cán bộ / SLA; (3) QAOA chỉ khả thi ≤ ~16 qubit nên **chưa có lợi thế thực tế** so với ILP; (4) `benchmark.py` còn gắn với PaySim/IEEE và dashboard cũ |

## 7. Checkpoint và cách nạp

| Checkpoint | Nạp bằng | Ghi chú |
|---|---|---|
| `gbdt_28_hi_medium.joblib` | `joblib.load` (`core.gbdt_model`) | Phụ thuộc scikit-learn 1.4.2 (ghim trong requirements) |
| `drre_r7_hi_medium.pt` | `src.dashboard.scoring_service.try_load_drre_checkpoint` → (model, risk_engine) | Dict gồm `model_config`, `drre_state_dict`, `risk_engine_state_dict`, `feature_columns`, `scenarios`, `run` |
| `models/` (29 GB) | — | Đa số checkpoint PaySim/IEEE/probe cũ; không dùng cho kết quả hiện tại |

Chấm DRRE trực tiếp trên web là **khởi động lạnh** (bộ nhớ hành vi trống), khác điểm trong gói (nối trạng thái từ đầu train) — giao diện đã ghi chú điều này.

## 8. Phân loại

| Module | Phân loại |
|---|---|
| GBDT 28 cột | Đã hoàn thiện (tái lập được) |
| Trộn 95/5 + hiệu chỉnh + ngưỡng | Đã có, cần nâng cấp (chọn và báo cáo trên cùng val) |
| DRRE v2 R7 | Đã có, cần nâng cấp (1 seed, lợi ích nhỏ, giả thuyết λ_BCE chưa đo) |
| SHAP TreeExplainer | Đã hoàn thiện (cho GBDT) |
| Giải thích α/β DRRE | Có mã nhưng chưa tích hợp |
| Phân tích mạng lưới | Đã có, cần nâng cấp (chưa có engine FAN-IN/FAN-OUT/chuỗi) |
| QAPE Greedy/ILP/SA | Đã có, cần nâng cấp (chi phí giả định, chưa theo hồ sơ) |
| QAOA | Có mã, chạy được ở quy mô nhỏ — chỉ nên trình bày như thử nghiệm |
| Quantum kernel / VQC | Có mã nhưng chưa tích hợp |
