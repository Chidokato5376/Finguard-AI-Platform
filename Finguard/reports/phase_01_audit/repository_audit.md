# Repository Audit — FinGuard AI (Phase 1)

*Ngày kiểm toán: 28/11/2026 · Nhánh `feat/drre-dot-2`, HEAD `bf5fa77` · Chế độ: CHỈ ĐỌC (không huấn luyện, không sửa mã, không ghi đè file).*

> Quy ước trạng thái dùng trong toàn bộ Phase 1:
> **Hoàn thiện** = có mã + được dùng trong kết quả/sản phẩm + có kiểm chứng (test hoặc tái lập số liệu).
> **Cần nâng cấp** = đang dùng nhưng có vấn đề đã xác định.
> **Có mã, chưa tích hợp** = mã tồn tại nhưng không nằm trên đường chạy của kết quả hiện tại hoặc web.
> **Chưa triển khai** = chưa có mã.
> Có mã ≠ đã kiểm chứng: mọi nhận định "đã kiểm chứng" bên dưới đều chỉ ra bằng chứng cụ thể.

## 1. Tổng quan cấu trúc

| Thư mục | Nội dung | Quy mô | Ghi chú kiểm toán |
|---|---|---|---|
| `src/data/` | loaders, preprocessing, features (20 cột gốc), graph_features, `scenarios/` (12 mô-đun kịch bản + stream/store/fx) | ~4,5 nghìn dòng | Đường chạy chính của mọi kết quả AMLWorld |
| `src/drre/` | DRRE v1 (`model.py`) và v2 (`model_v2.py`), behavior memory, attention, graph encoder, `past_graph.py`, `train.py`, `losses.py` | ~4 nghìn dòng | v2 + đồ thị quá khứ là bản đang dùng (R7) |
| `src/evaluation/` | `metrics.py`, `stateful_scoring.py` (chấm điểm nối trạng thái) | | Dùng cho bảng xếp hạng |
| `src/explainability/` | `explain.py` (α/β nội sinh DRRE v1), `attribution.py` (SHAP/khác) | | Web dùng SHAP riêng trong `prototype/inference.py` |
| `src/qape/` | `qubo.py`, `solvers.py` (Greedy, ILP/PuLP, SA/dwave-neal, QAOA/Qiskit), `benchmark.py` | | Solvers được web gọi thật; `benchmark.py` còn gắn với PaySim/IEEE |
| `src/quantum/` | quantum kernel, VQC | | Có test, **không** nằm trên đường chạy kết quả (config `quantum.enabled: false`) |
| `src/augmentation/`, `src/knowledge/` | sinh dữ liệu tăng cường bằng LLM, RAG kiến thức | ~5,3 nghìn dòng (cùng quantum, dashboard) | Không dùng trong kết quả AMLWorld |
| `src/dashboard/` | dashboard Streamlit thế hệ 1 (`app.py`, `app_pages/`), `scoring_service.py` | | Web hiện tại chỉ mượn `try_load_drre_checkpoint` từ `scoring_service.py` |
| `scripts/` | `leaderboard.py`, `r1_scenarios.py`, `p2_stacking.py`, `build_prototype_bundle.py`, `drre_contribution.py`, các `run_r*.sh/.bat` | 24 file | Đường tái lập R0–R7 |
| `prototype/` | **Web đang triển khai** (Streamlit): `app.py`, `core.py`, `inference.py`, `cases.py`, `ui.py`, `views/` (11 trang), `bundle/` (~35 MB) | ~2,3 nghìn dòng | Xem mục 4 |
| `tests/` | 25 file pytest | 402 test | **402/402 đạt, 40,9 s** (28/11/2026, Python 3.10.0) |
| `notebooks/` | 01–05 (preprocessing, behavior memory, graph encoder, DRRE, QAPE) | | Sửa lần cuối 21/07/2026, **không nhắc AMLWorld** → lỗi thời so với pipeline hiện tại |
| `config/config.yaml` | cấu hình trung tâm | | Còn trỏ PaySim/IEEE-CIS/Synthetic VN; GraphSAGE 2 lớp — **không khớp** cấu hình R7 thực tế (BiEdge 3 lớp, AMLWorld) |
| `models/` | 29 GB checkpoint | | Phần lớn là thí nghiệm cũ (PaySim, IEEE, probe); checkpoint dùng cho web đã chép vào `prototype/bundle/models/` |
| `data/` | raw (PaySim/IEEE/synthetic cũ), `processed_*` (AMLWorld HI-Small = `processed_aml_v2`, HI-Medium, LI-Small, LI-Medium) | ~11 GB | CSV gốc AMLWorld nằm ở thư mục cha `D:\Risk Management - HVTC Competition\` |
| `reports/` | r0–r7, gate1, leaderboard, runs, eval | | Nguồn số liệu của báo cáo vòng 2 |
| `docs/` | kiến trúc, lộ trình, rà soát logic 14/11, kịch bản chung kết | | `architecture.md` mô tả DRRE v1 |

## 2. Sơ đồ kiến trúc mã nguồn (đường chạy THỰC TẾ của kết quả AMLWorld)

```
CSV gốc AMLWorld (HI-Small / HI-Medium / LI-*)            *_Patterns.txt
        │  src/data/loaders.load_amlworld (Amount Paid, bank_account)   │ loaders.load_amlworld_patterns
        ▼                                                               ▼
src/data/preprocessing.run_pipeline ──► features.add_causal_features (18–20 cột gốc, tích lũy quá khứ)
        │                           └─► graph_features.add_graph_features (dòng tiền vào/ra quá khứ)
        │                           └─► add_eval_universe (loại wire, reinvestment)  ◄── attach_laundering_pattern
        │  time_based_split 70/15/15
        ▼
data/processed_*/amlworld_{train,val,test}.parquet
        │
        ├─► scripts/build_scenarios.py ──► src/data/scenarios/* (12 mô-đun, cửa sổ [t−W, t)) ──► scenarios/store
        │
        ├─► scripts/r1_scenarios.py   (GBDT, ablation từng mô-đun → chốt mule_chain + cross_bank_fx + cycle)
        ├─► src/drre/train.py         (DRRE v2 + past_graph, R2–R7)  ──► models/drre_*.pt
        ├─► scripts/leaderboard.py    (GBDT/RF/Logistic/DRRE trên val, bootstrap, recall theo kiểu hình)
        ├─► scripts/p2_stacking.py    (trộn thứ hạng GBDT + DRRE, chọn w trên nửa đầu val)
        └─► scripts/build_prototype_bundle.py ──► prototype/bundle/ (khung 3 giờ val, GBDT joblib, ngưỡng, hiệu chỉnh)
                                                        │
prototype/app.py (Streamlit) ── core.py (nạp gói, thang điểm, mức, hiệu chỉnh, chấm DRRE trực tiếp)
                              ├─ inference.py (kiểm tra đầu vào, SHAP TreeExplainer, cụm, rủi ro tài khoản)
                              ├─ cases.py (4 luồng nghiệp vụ PCRT, hồ sơ, phân quyền, nhật ký — lưu theo phiên)
                              └─ views/*.py  ── src.qape.solvers (Greedy, ILP, SA, QAOA)
```

Quan hệ phụ thuộc chính: `prototype` → `src.drre.{train,past_graph}`, `src.evaluation.stateful_scoring`, `src.dashboard.scoring_service` (chỉ hàm nạp checkpoint), `src.qape.{qubo,solvers}`. Không phụ thuộc `src.augmentation`, `src.knowledge`, `src.quantum`.

## 3. Phân loại từng thành phần

| Thành phần | Trạng thái | Bằng chứng / vấn đề |
|---|---|---|
| Loader + tiền xử lý AMLWorld | **Hoàn thiện** | Test `test_amlworld_loader.py`; kiểm tra header; tách theo thời gian; mã hóa danh mục học trên train |
| 18 đặc trưng gốc + 10 đặc trưng kịch bản (28 cột) | **Hoàn thiện / cần nâng cấp** | Test `test_features.py`, `test_scenarios.py` (bất biến nhân quả). Vấn đề: đặc trưng gốc phụ thuộc thứ tự dòng trong cùng phút (xem `feature_audit.csv`) |
| 9 mô-đun kịch bản còn lại (fan_in, fan_out, gather_scatter, hub, synchronized, cash_structuring, integration, temporal_windows, scatter_gather) | **Có mã, chưa tích hợp** | Đã đo trong R1; không vào bộ 28 cột vì KTC 95% chứa 0 trên HI-Small (xem `evaluation_audit.md`) |
| GBDT 28 cột (HistGradientBoosting) | **Hoàn thiện** | Học lại khớp điểm bảng xếp hạng, lệch tối đa 3e-8 |
| DRRE v2 R7 (HI-Medium) | **Hoàn thiện, cần nâng cấp** | Checkpoint + manifest (commit, seed 42). Chỉ 1 seed; `git_dirty: true` lúc train |
| Trộn hệ thống 95/5 + hiệu chỉnh isotonic + ngưỡng | **Hoàn thiện, cần nâng cấp** | Ngưỡng và hiệu chỉnh chọn và báo cáo trên CÙNG tập val (lạc quan) |
| SHAP (web) | **Hoàn thiện** | TreeExplainer trên GBDT; tổng SHAP khớp đầu ra mô hình tới 1e-14 |
| Giải thích α/β nội sinh DRRE (`src/explainability/explain.py`) | **Có mã, chưa tích hợp** | Viết cho DRRE v1; v2 bỏ β khỏi đường tính điểm |
| Phân tích mạng lưới (web) | **Cần nâng cấp** | Thành phần liên thông trên cạnh bị cảnh báo; chưa có FAN-IN/FAN-OUT/chuỗi trung gian; chưa kiểm định bằng nhãn kiểu hình |
| QAPE (Greedy/ILP/SA/QAOA) | **Hoàn thiện (thử nghiệm)** | Test `test_qape*.py`. Chi phí xử lý trên web là **giả định minh họa** |
| Quản lý hồ sơ PCRT (`cases.py`, 3 trang) | **Có mã, chưa commit; cần nâng cấp** | Chạy được (AppTest 10 trang không lỗi); lưu theo phiên, chưa có DB, chưa có Reviewer/Admin, chưa có unit test riêng |
| Quantum kernel / VQC | **Có mã, chưa tích hợp** | Test đạt; `quantum.enabled: false` |
| Dashboard thế hệ 1 (`src/dashboard/app.py`) | **Có mã, chưa tích hợp** (lỗi thời) | Thay bằng `prototype/` |
| Notebooks 01–05 | **Lỗi thời** | Không phản ánh AMLWorld |
| Augmentation LLM, Knowledge RAG | **Có mã, chưa tích hợp** | Ngoài phạm vi kết quả |

## 4. Ứng dụng Streamlit đang triển khai (`prototype/`)

- 11 trang trong 3 nhóm: Giám sát (Overview, Alert Center, Transaction Analysis); Nghiệp vụ PCRT (Quy trình, Tiếp nhận, Hồ sơ); Phân tích & mô hình (Network, Explainable AI, Model Insights, Quantum, Data & Checkpoints).
- Dữ liệu: khung 09:00–12:00 13/09/2022 của val HI-Medium (233.762 giao dịch, 376 nhãn dương) + ngữ cảnh đồ thị ±24 h quanh 300 cảnh báo.
- Phát hiện khi kiểm toán:
  1. **Công thức LaTeX ở trang Quantum bị lỗi hiển thị**: `views/quantum.py:31` chứa ký tự form-feed (0x0C) thay cho `\f` của `\forall`, nên công thức hiện "orall".
  2. Thay đổi Nghiệp vụ PCRT (4 file mới + 4 file sửa) **chưa commit**.
  3. `inference.account_risk` đã được sửa (29 s → 0,4 s) trong thay đổi chưa commit; bản đang triển khai vẫn là bản chậm.
- Môi trường: local Python 3.10.0; triển khai Streamlit Cloud Python 3.12 với `prototype/requirements.txt` riêng (torch CPU, numpy<2, scikit-learn 1.4.2, shap 0.49.1).

## 5. Cấu hình & môi trường

| Mục | Hiện trạng | Vấn đề |
|---|---|---|
| `config/config.yaml` | Nguồn PaySim/IEEE/Synthetic VN; DRRE GraphSAGE 2 lớp; `risk_scoring` 30/70; QAPE ngưỡng critical 90 | Không phản ánh cấu hình R7 (tham số thực truyền qua dòng lệnh `scripts/run_r7.sh`) |
| `requirements.txt` (gốc) | Ghim numpy<2, torch ≥ 2.2, qiskit, torch-geometric | Có ghi chú tương thích rõ ràng |
| `prototype/requirements.txt` | Ghim phiên bản để triển khai | Đã kiểm tra bằng uv cho Linux (vòng 2) |
| Manifest truy nguyên | `reports/runs/*.json`, khóa `run` trong checkpoint | R7 ghi `git_dirty: true` → commit không đủ để tái lập chính xác |

## 6. Kiểm thử tự động

- `pytest tests` (28/11/2026): **402 passed, 0 failed, 63 cảnh báo** (cảnh báo deprecation của Qiskit).
- Phủ tốt: loader, đặc trưng, kịch bản (bất biến nhân quả), DRRE train/resume, past graph, chấm điểm nối trạng thái, QAPE, leaderboard.
- **Không có test** cho `prototype/` (core, inference, cases, views). Phase 1 đã chạy kiểm tra khói bằng `streamlit.testing.AppTest` cho 10 trang (không lỗi), nhưng đó không phải test hồi quy trong repo.
