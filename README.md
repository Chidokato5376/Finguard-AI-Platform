# FinGuard AI — Intelligent Transaction Risk Management

> **Nền tảng phát hiện và quản lý rủi ro rửa tiền cho ngân hàng số: mô hình học máy trên dữ liệu giao dịch, giải thích bằng SHAP, phân tích mạng lưới, quy trình nghiệp vụ phòng, chống rửa tiền (PCRT) và tối ưu phân bổ nguồn lực điều tra (QUBO / QAOA).**

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.x-6929C4?style=flat-square&logo=qiskit&logoColor=white)](https://qiskit.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](Finguard/tests)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange?style=flat-square)]()

**AI-Quantum Challenge 2026** · Đội **CMET** (mã đội AQ2026-111) · Khoa Toán Kinh tế, Đại học Kinh tế Quốc dân · Trưởng nhóm: Phạm Tiến Dũng

**🔗 Live demo:** [finguard-ai-platform-hnjbpjzx27wchhtaraemjf.streamlit.app](https://finguard-ai-platform-hnjbpjzx27wchhtaraemjf.streamlit.app/)

---

## Mục lục

1. [FinGuard AI làm gì](#1-finguard-ai-làm-gì)
2. [Kết quả chính](#2-kết-quả-chính)
3. [Kiến trúc hệ thống](#3-kiến-trúc-hệ-thống)
4. [Ứng dụng web](#4-ứng-dụng-web)
5. [Dữ liệu](#5-dữ-liệu)
6. [Cài đặt & chạy](#6-cài-đặt--chạy)
7. [Cấu trúc repository](#7-cấu-trúc-repository)
8. [Lộ trình FinGuard AI 2.0](#8-lộ-trình-finguard-ai-20)
9. [Giới hạn & nguyên tắc sử dụng](#9-giới-hạn--nguyên-tắc-sử-dụng)

---

## 1. FinGuard AI làm gì

FinGuard AI chấm điểm **100% giao dịch**, chọn ra số ít giao dịch đáng ngờ nhất cho cán bộ PCRT, **giải thích vì sao** từng giao dịch bị cảnh báo, chỉ ra **mạng lưới tài khoản** liên quan, và đưa cảnh báo vào **hồ sơ vụ việc** theo đúng quy trình nghiệp vụ của ngân hàng — tới bước dự thảo báo cáo giao dịch đáng ngờ (STR) để lãnh đạo phê duyệt.

| Thành phần | Vai trò |
|---|---|
| **GBDT M2s** (42 đặc trưng) | Bộ chấm điểm của web: 18 đặc trưng hành vi (bản không phụ thuộc thứ tự dòng cùng phút) + 10 đặc trưng kịch bản (chuỗi trung gian, liên ngân hàng / đổi tiền, vòng tròn) + 14 đặc trưng mạng lưới FAN-IN / FAN-OUT / trung gian |
| **DRRE R7** (Dynamic Risk Representation Engine) | Mô hình học sâu nghiên cứu: bộ nhớ hành vi (GRU, K-slot) + đồ thị giao dịch chỉ dùng quá khứ (BiEdge 3 lớp). Không còn trong điểm của web |
| **SHAP** | Giải thích từng giao dịch và toàn cục (TreeExplainer trên GBDT) |
| **Phân tích mạng lưới** | Cụm tài khoản nối bởi giao dịch bị cảnh báo, đường đi của tiền |
| **Nghiệp vụ PCRT** | 4 luồng tiếp nhận, hồ sơ vụ việc, phân quyền theo vai trò, nguyên tắc nhiều mắt, nhật ký kiểm toán, báo cáo STR có phiên bản (rà soát → phê duyệt, xuất DOCX / PDF / ZIP, nộp mô phỏng) |
| **QAPE** | Chọn cảnh báo cho ca trực và phân bổ hồ sơ cho cán bộ theo ưu tiên, giờ ước tính, hạn, quỹ giờ: FIFO, ưu tiên, Greedy, ILP, QUBO (ủ mô phỏng), QAOA (thử nghiệm) |

FinGuard AI **hỗ trợ** cán bộ; quyết định cuối cùng (chặn, lập và gửi STR) luôn do con người đưa ra.

## 2. Kết quả chính

**Kiểm định độc lập trên tập test IBM AMLWorld HI-Medium** (chạy một lần theo giao thức đăng ký trước, 5 seed; 4.601.640 giao dịch, 4.580 rửa tiền):

| Mô hình | AUPRC test | ROC-AUC | Precision@1000 | 🔴 Precision / Recall |
|---|---|---|---|---|
| **GBDT M2s (web)** | **0,523 ± 0,005** | 0,986 | 94,8% | 69,5% / 44,1% |
| GBDT M0s (bỏ mạng lưới) | 0,493 ± 0,006 | 0,985 | 92,9% | 70,0% / 41,2% |
| GBDT 18 cột gốc | 0,309 ± 0,010 | 0,983 | 70,4% | 43,2% / 27,4% |
| GBDT 28 (M0, web cũ, có rò rỉ thứ tự) | 0,555 ± 0,014 | 0,986 | 97,7% | 84,6% / 43,4% |

- M2s phát hiện **94,9%** số vụ có kiểu hình; với 71 vụ hoàn toàn mới, 91,5% so với 85,9% của M0.
- Đặc trưng mạng lưới FA 2.0: +0,030 AUPRC test, KTC 95% [+0,020; +0,042].
- Chi tiết: [`Finguard/docs/fa2/FA_2.0_Model_Evaluation.md`](Finguard/docs/fa2/FA_2.0_Model_Evaluation.md).

**Kết quả nghiên cứu đợt 2** (validation HI-Medium: 4.603.545 giao dịch, 5.489 rửa tiền; dùng để chọn cấu hình, một seed; các mô hình 28 cột dưới đây có rò rỉ thứ tự dòng cùng phút):

| Mô hình | AUPRC | ROC-AUC | Bắt đúng trong 500 / 1.000 / 2.000 cảnh báo đầu |
|---|---|---|---|
| **GBDT 28 đặc trưng** | **0,594** | 0,988 | 485 / 982 / 1.914 |
| GBDT 20 đặc trưng gốc | 0,516 | 0,986 | 480 / 967 / 1.859 |
| DRRE R7 | 0,422 | 0,981 | 435 / 809 / 1.423 |
| Random Forest 28 | 0,419 | 0,983 | 495 / 950 / 1.545 |
| Logistic Regression 28 | 0,058 | 0,975 | 25 / 45 / 82 |
| Ngẫu nhiên | 0,001 | 0,502 | 0 / 0 / 2 |

- **Ngưỡng của web cũ** — Mức 🔴 Chặn ngay (0,077% giao dịch): 79,5% là rửa tiền thật, bắt 51% số vụ. Mức 🟡 Cần xác minh (0,319%): bắt 70% số vụ. Ngưỡng hiện tại của M2s chọn trên val-chọn: xem bảng test ở trên.
- **Đặc trưng theo kịch bản**: +0,079 AUPRC trên HI-Medium (KTC 95% [0,067; 0,088]); trên bộ ít rửa tiền LI-Small, AUPRC tăng từ 0,070 lên 0,165.
- **DRRE bổ sung cho GBDT**: trộn thứ hạng 95/5 tăng +0,018 AUPRC (KTC 95% [0,010; 0,027]), trọng số chọn trên nửa đầu val, đo trên nửa sau.
- **Phân bổ ca trực (QAPE)**, 20 cảnh báo / 2,5 giờ: ILP xử lý được 5 vụ thật so với 2 vụ khi làm theo thứ tự đến.
- **Tốc độ** (đo Phase 8, cắm sạc): GBDT M2s ~2 µs / giao dịch theo lô; phân tích mạng lưới 4,7 triệu giao dịch ~40 giây.

> **Lưu ý kiểm định (Phase 1–2 FA 2.0):** các con số trên là trên tập validation, đã được dùng để chọn cấu hình, một seed. Kiểm toán Phase 2 phát hiện 14 đặc trưng gốc phụ thuộc thứ tự ghi file của các giao dịch **cùng phút** trong AMLWorld; bản tính lại nghiêm ngặt (không phụ thuộc thứ tự) cho AUPRC thấp hơn: trên nửa đầu val HI-Medium, 0,612 → 0,558; thêm 21 đặc trưng Rapid Fund Dispersion nâng lại lên 0,573. Chi tiết: [`Finguard/reports/phase_02_feature_engineering/`](Finguard/reports/phase_02_feature_engineering/). Phase 3 chọn cấu hình không rò rỉ **M2s**: AUPRC nửa sau val HI-Medium 0,537 so với 0,526 của bản không rò rỉ gốc (+0,011, KTC 95% [+0,003; +0,020]) — [`Finguard/reports/phase_03_detection/`](Finguard/reports/phase_03_detection/). **Kiểm định độc lập (Phase 8):** tập test HI-Medium (4,6 triệu giao dịch, 4.580 dương) chạy **một lần** theo giao thức đăng ký trước, 5 seed. Kết quả:
> - **M2s:** AUPRC **0,523 ± 0,005**, ROC-AUC 0,986; 🔴 precision 69,5% / recall 44,1%; phát hiện 94,9% số vụ có kiểu hình.
> - **M2s − M0s:** +0,030, KTC 95% [+0,020; +0,042].
> - **Mô hình web cũ M0:** 0,555 ± 0,014, cao hơn nhờ thứ tự dòng cùng phút; với 71 vụ hoàn toàn mới, M0 phát hiện 85,9% so với 91,5% của M2s.
> - **Web đã chuyển sang M2s** (29/11/2026).
>
> Chi tiết: [`Finguard/docs/fa2/FA_2.0_Model_Evaluation.md`](Finguard/docs/fa2/FA_2.0_Model_Evaluation.md).

## 3. Kiến trúc hệ thống

```
Giao dịch ─► Kiểm tra dữ liệu ─► Đặc trưng (chỉ dùng quá khứ) ─► GBDT M2s (42 cột) ─► Điểm hệ thống ─► Hiệu chỉnh xác suất
                                                                                        │
                                       ┌────────────────────────────────────────────────┘
                                       ▼
                     Mức 🔴 / 🟡 / 🟢 ─► Giải thích SHAP ─► Mạng lưới & đường đi của tiền
                                       │
                                       ▼
        Hồ sơ vụ việc (4 luồng) ─► Điều tra ─► Kết luận ─► Phê duyệt 4 mắt ─► Dự thảo STR ─► Lưu trữ / học lại
                                       ▲
                             QAPE phân bổ ca trực (Greedy / ILP / QUBO / QAOA)
```

- **Đặc trưng nhân quả**: mọi cửa sổ có dạng `[t − W, t)`, bỏ cả giao dịch cùng phút; có kiểm thử "thêm dữ liệu tương lai không đổi giá trị cũ".
- **DRRE v2**: đồ thị quá khứ 24 giờ, khối 2.048 giao dịch, BiEdge 3 lớp, fanout 10, nối trạng thái hành vi qua các epoch; hàm mất mát `L_pred + 0,5·L_contrast + 0,3·L_BCE`.
- **Thang điểm**: phân vị trên toàn tập validation → trộn thứ hạng → hồi quy đẳng trương (isotonic) ra xác suất ước tính.

## 4. Ứng dụng web

Streamlit, giao diện Dark Navy / Cyan, 12 trang trong 3 nhóm; chạy thật trên **233.762 giao dịch** của val HI-Medium (09:00–12:00 ngày 13/09/2022, 376 vụ rửa tiền) bằng các mô hình đã huấn luyện — không huấn luyện lại, không dữ liệu giả lập kết quả.

| Nhóm | Trang | Nội dung |
|---|---|---|
| **Giám sát** | Overview Dashboard | Chỉ số tổng quan, phân bố mức rủi ro |
| | Alert Center | Hàng đợi cảnh báo 🔴/🟡, lọc, trạng thái điều tra, **mở hồ sơ Luồng 3** từ cảnh báo |
| | Transaction Analysis | Tải tệp giao dịch, kiểm tra đầu vào, chấm GBDT M2s trực tiếp, SHAP từng dòng |
| **Nghiệp vụ PCRT** | Quy trình nghiệp vụ | Vòng đời 13 trạng thái, 4 nguồn, quy tắc chuyển trạng thái, ma trận phân quyền |
| | Tiếp nhận hồ sơ | Biểu mẫu theo 4 nguồn, tra cứu nhanh tài khoản; chặn tạo trùng hồ sơ cho cùng cảnh báo |
| | Hồ sơ vụ việc | Tiến trình, bằng chứng (giao dịch, mạng lưới, SHAP), quyết định & phê duyệt, báo cáo STR, nhật ký; chỉ hiện thao tác hợp lệ với vai trò; chuyển cán bộ, gộp, tách hồ sơ |
| | Investigation Workspace | Mở cảnh báo / mạng lưới / tài khoản / hồ sơ: tóm tắt bằng chứng, dòng thời gian, truy vết dòng tiền, mạng lưới tương tác (chọn, lọc, mở rộng), SHAP, ghi chú điều tra |
| | Báo cáo STR | Bản nháp 11 nhóm tổng hợp từ hồ sơ (trường thiếu được đánh dấu, không tự điền), kiểm tra báo cáo, vòng cán bộ lập → rà soát → phê duyệt, phiên bản & so sánh, xuất DOCX / PDF / gói ZIP có manifest SHA-256, nộp **mô phỏng** |
| | Phân bổ hồ sơ (QAPE) | Hàng đợi hồ sơ chưa phân công, quỹ giờ cán bộ, so sánh 6 phương pháp + cận LP; lãnh đạo bấm áp dụng phân công |
| | Quản trị & nhật ký | Người dùng & vai trò, nhật ký kiểm toán toàn hệ thống (lọc, tải CSV), cấu hình quy trình, đặt lại dữ liệu minh họa |
| **Phân tích & mô hình** | Fraud Network Intelligence | 151 cụm tài khoản đáng ngờ, khám phá mạng lưới, lịch sử tài khoản |
| | Explainable AI | SHAP toàn cục và từng giao dịch, đường đi của tiền |
| | Model Insights | Bảng xếp hạng, đường học R2→R7, ma trận nhầm lẫn, kết quả theo kiểu rửa tiền |
| | Quantum Optimization | Công thức QUBO, so sánh FIFO / Greedy / ILP / SA / QAOA |
| | Data & Checkpoints | Tải checkpoint R2–R7, GBDT, dữ liệu mẫu, lệnh tái lập |

**Bốn luồng nghiệp vụ PCRT** cùng đổ về một hồ sơ vụ việc:

| Luồng | Khởi phát | Chuỗi xử lý |
|---|---|---|
| 1 · Báo cáo nội bộ | Chi nhánh / Phòng giao dịch phát hiện tại quầy | Bộ phận PCRT tiếp nhận & phân công → điều tra → kết luận STR → lãnh đạo duyệt → gửi NHNN |
| 2 · Yêu cầu từ cơ quan nhà nước | NHNN, Bộ Công an, Viện kiểm sát, Tòa án, cơ quan thuế… | Tiếp nhận văn bản → phân công → rà soát → lập kết quả → duyệt → phản hồi đúng hạn |
| 3 · Giám sát tự động | Engine chấm điểm (mô hình / quy tắc) | Phân bổ hàng đợi (QAPE) → cán bộ đánh giá → điều tra / đóng báo động giả → STR → duyệt → NHNN |
| 4 · Rà soát định kỳ | Danh sách khách hàng rủi ro cao | Rà soát tăng cường (EDD) → đề xuất xếp hạng / biện pháp → duyệt → cập nhật hồ sơ rủi ro |

Vai trò demo (chọn ở thanh bên): Cán bộ Chi nhánh, Cán bộ điều tra, Cán bộ rà soát, Lãnh đạo PCRT, Quản trị hệ thống. Hồ sơ đi qua vòng **điều tra → rà soát → phê duyệt**; người điều tra không tự rà soát, người điều tra / rà soát không tự phê duyệt; AI chỉ tạo cảnh báo và hồ sơ ở trạng thái Mới, không có đường nào để kết luận, phê duyệt hay gửi báo cáo. Quyền được kiểm ở tầng xử lý (`src/cases/`), không chỉ ở giao diện. Hồ sơ lưu bền vững trong SQLite (`Finguard/prototype/data/cases.sqlite`); nhật ký kiểm toán ghi giá trị trước / sau / lý do và không sửa, xóa được. Báo cáo STR chỉ lập được khi lãnh đạo đã phê duyệt kết luận STR, và hồ sơ chỉ chuyển «Đã báo cáo» khi báo cáo đã qua rà soát, phê duyệt rồi nộp. Bước "gửi NHNN / phản hồi cơ quan" là **mô phỏng**: hệ thống không có kết nối nào tới NHNN.

## 5. Dữ liệu

[IBM Transactions for Anti-Money Laundering (AMLWorld)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) — dữ liệu giao dịch ngân hàng **mô phỏng**, có nhãn rửa tiền cấp giao dịch và nhóm giao dịch theo 8 kiểu rửa tiền (FAN-IN, FAN-OUT, GATHER-SCATTER, SCATTER-GATHER, STACK, CYCLE, BIPARTITE, RANDOM).

| Bộ | Giao dịch | Rửa tiền | Dùng cho |
|---|---|---|---|
| HI-Medium | 31.898.238 | 35.230 | Mô hình chính, bảng xếp hạng, web |
| HI-Small | 5.078.345 | 5.177 | Phát triển, chọn đặc trưng (R1), DRRE R2–R5 |
| LI-Small | 6.924.049 | 3.565 | Kiểm tra độ bền khi rất ít rửa tiền |

Chia theo thời gian 70 / 15 / 15; các ngày cuối file (bộ sinh dữ liệu đã tắt giao dịch hợp lệ) được tách riêng. Hai hình thức Wire và Reinvestment không có nhãn dương nào nên nằm ngoài vũ trụ chấm điểm. CSV gốc không nằm trong repository (tải từ Kaggle); web dùng gói đã dựng sẵn `Finguard/prototype/bundle/` (~35 MB).

## 6. Cài đặt & chạy

**Chạy web (chỉ cần gói prototype):**

```bash
git clone https://github.com/Chidokato5376/FinGuard-AI-Platform.git
cd FinGuard-AI-Platform
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r Finguard/prototype/requirements.txt
streamlit run Finguard/prototype/app.py
```

**Môi trường nghiên cứu đầy đủ** (huấn luyện, kiểm thử, lượng tử): `pip install -r Finguard/requirements-huan-luyen.txt` (Python 3.10; ghim đúng phiên bản của web). Không dùng `Finguard/requirements.txt` cho việc này: tệp đó không ghim chặt, pip có thể cài scikit-learn mới hơn và mô hình đã lưu sẽ không mở được.

| Việc | Lệnh (chạy trong `Finguard/`) |
|---|---|
| Kiểm thử | `python -m pytest tests -q` |
| Tiền xử lý AMLWorld (cần khoảng 21 GB RAM, ~12 phút) | `python -m src.data.preprocessing --source amlworld --raw-path ../../HI-Medium_Trans.csv --patterns-path ../../HI-Medium_Patterns.txt --min-daily-volume 100000 --output data/processed_hi_medium` |
| Đặc trưng của mô hình web | `python -X utf8 scripts/build_scenarios.py --processed-dir data/processed_hi_medium --raw-csv ../../HI-Medium_Trans.csv --scenarios mule_chain,cross_bank_fx,cycle,base_strict,rfd_fan_in,rfd_fan_out,rfd_intermediary` |
| Học lại mô hình web (GBDT M2s, ~4 phút) | `python -X utf8 scripts/phase3_benchmark.py fit --dataset HI-Medium --only G_M2s` |
| Máy RAM 8 GB: thay ba lệnh trên bằng bộ nhỏ HI-Small (5 triệu giao dịch) | `python -m src.data.preprocessing --source amlworld --raw-path ../../HI-Small_Trans.csv --patterns-path ../../HI-Small_Patterns.txt --min-daily-volume 100000 --output data/processed_aml_v2`, rồi hai lệnh sau với `--processed-dir data/processed_aml_v2 --raw-csv ../../HI-Small_Trans.csv` và `--dataset HI-Small` |
| Kiểm tra dữ liệu + đặc trưng FA 2.0 | `python -X utf8 scripts/fa2_pipeline.py --dataset HI-Medium --keep-awake` |
| Bảng xếp hạng | `python -X utf8 scripts/leaderboard.py --processed-dir data/processed_hi_medium --drre R7=models/drre_r7_hi_medium.pt` |
| Dựng lại gói web | `python -X utf8 scripts/build_prototype_bundle.py` |

**Triển khai Streamlit Community Cloud:** Main file `Finguard/prototype/app.py`, Python 3.12; `requirements.txt` cạnh file chạy được ưu tiên (torch bản CPU cho Linux); `.streamlit/config.toml` và `packages.txt` (phông DejaVu cho xuất PDF tiếng Việt) ở gốc repository.

## 7. Cấu trúc repository

```
FinGuard-AI-Platform/
├── Finguard/                       # Dự án chính
│   ├── prototype/                  # Web: app.py, core.py, inference.py, cases.py, investigation.py, ui.py, views/, bundle/ (gồm network/), data/ (CSDL hồ sơ, không đưa lên git)
│   ├── src/
│   │   ├── cases/                  # Case Management: CSDL SQLite, CaseService (RBAC, máy trạng thái, nhật ký kiểm toán)
│   │   ├── data/                   # loader, tiền xử lý, đặc trưng, validation, scenarios/ (17 mô-đun đặc trưng)
│   │   ├── drre/                   # DRRE v1/v2, đồ thị quá khứ, huấn luyện
│   │   ├── evaluation/             # chỉ số, chấm điểm nối trạng thái
│   │   ├── explainability/         # SHAP, giải thích α/β
│   │   ├── network/                # Rapid Fund Dispersion Engine: đồ thị, phát hiện mẫu, chỉ báo rủi ro mạng lưới
│   │   ├── qape/                   # QUBO, Greedy, ILP, SA, QAOA; case_allocation.py — phân bổ hồ sơ cho cán bộ
│   │   ├── reporting/              # Báo cáo STR: dựng bản nháp, vòng duyệt & phiên bản, xuất DOCX / PDF / ZIP
│   │   └── quantum/                # quantum kernel, VQC (thử nghiệm)
│   ├── scripts/                    # bảng xếp hạng, R1–R7, dựng gói web, pipeline FA 2.0
│   ├── tests/                      # pytest
│   ├── config/                     # config.yaml, fa2_features.yaml, fa2_network.yaml, fa2_case_workflow.yaml, fa2_str_reporting.yaml, fa2_qape_cases.yaml
│   ├── reports/                    # kết quả R0–R7, phase_01 … phase_08 của FA 2.0
│   └── docs/                       # kiến trúc, lộ trình, rà soát; fa2/ — 7 tài liệu cuối FA 2.0
├── Finguard-Demo/                  # Bản demo vòng 1 (heuristic, dữ liệu tổng hợp) — lưu trữ
├── .streamlit/config.toml          # chủ đề giao diện cho Streamlit Cloud
└── LICENSE
```

## 8. Lộ trình FinGuard AI 2.0

| Phase | Nội dung | Trạng thái |
|---|---|---|
| 1 · Kiểm toán dự án & dữ liệu | Repo, dữ liệu, mô hình, 28 đặc trưng, nhãn & kiểu hình, đánh giá — [`reports/phase_01_audit/`](Finguard/reports/phase_01_audit/) | ✅ Xong |
| 2 · Data & Feature Engineering | Kiểm tra dữ liệu tự động, 21 đặc trưng Rapid Fund Dispersion (FAN-IN, FAN-OUT, chuyển tiếp, trung gian), phát hiện & sửa rò rỉ thứ tự cùng phút — [`reports/phase_02_feature_engineering/`](Finguard/reports/phase_02_feature_engineering/) | ✅ Xong |
| 3 · Detection Engine | Tái lập baseline (lệch 3·10⁻⁸), benchmark M0–M4 bản gốc & bản không rò rỉ, ablation, theo kiểu hình, SHAP; chọn **M2s** (28 cột strict + 14 cột mạng lưới) — [`reports/phase_03_detection/`](Finguard/reports/phase_03_detection/) | ✅ Xong |
| 4 · Rapid Fund Dispersion Engine | `src/network/`: đồ thị có hướng theo thời gian, FAN-IN / FAN-OUT / chuyển tiếp / chuỗi nhiều tầng / gom-rồi-tỏa, mạng con có mã ổn định, chỉ báo rủi ro mạng lưới (AUPRC cấp mạng con 0,72) — [`reports/phase_04_network_engine/`](Finguard/reports/phase_04_network_engine/) | ✅ Xong |
| 5 · Investigation Workspace | Trang mới: tóm tắt bằng chứng 8 mục, dòng thời gian, truy vết dòng tiền (quan sát được ↔ suy luận), mạng lưới tương tác, SHAP, ghi chú điều tra có đính kèm & xác minh — [`reports/phase_05_investigation/`](Finguard/reports/phase_05_investigation/) | ✅ Xong |
| 6 · Case Management & Human-in-the-loop | `src/cases/`: CSDL SQLite 13 bảng, 4 nguồn tiếp nhận, 13 trạng thái điều khiển bằng cấu hình, RBAC ở tầng xử lý, nguyên tắc nhiều mắt, chuyển cán bộ / gộp / tách hồ sơ, nhật ký kiểm toán chỉ ghi thêm; trang Quản trị & nhật ký — [`reports/phase_06_case_management/`](Finguard/reports/phase_06_case_management/) | ✅ Xong |
| 7 · STR Reporting & QAPE theo hồ sơ | `src/reporting/`: bản nháp STR 11 nhóm từ hồ sơ (đánh dấu thiếu, không tự điền), 10 kiểm tra báo cáo, vòng cán bộ lập → rà soát → phê duyệt có phiên bản chỉ ghi thêm, xuất DOCX / PDF / ZIP, nộp mô phỏng; `src/qape/case_allocation.py`: phân bổ hồ sơ cho cán bộ, benchmark 6 phương pháp trên 30 lô mô phỏng (ILP đạt 98,4% cận LP, FIFO bỏ sót 162 hồ sơ bắt buộc, QAOA không có lợi thế) — [`reports/phase_07_str_qape/`](Finguard/reports/phase_07_str_qape/) | ✅ Xong |
| 8 · Kiểm định cuối | Tập test chạy **một lần** theo giao thức đăng ký trước, 5 seed (M2s AUPRC 0,523 ± 0,005), nhiều seed trên val, ablation; độ bền engine mạng lưới trên dữ liệu mô phỏng; quy trình đầu-cuối 14 bước; bảo mật & phân quyền; hiệu năng; 3 kịch bản demo; 7 tài liệu cuối — [`docs/fa2/`](Finguard/docs/fa2/), [`reports/phase_08_validation/`](Finguard/reports/phase_08_validation/) | ✅ Xong |

## 9. Giới hạn & nguyên tắc sử dụng

- **Dữ liệu mô phỏng**: AMLWorld do IBM sinh ra; một số đặc tính (ACH chiếm ~87% nhãn dương, thứ tự giao dịch cùng phút, các ngày cuối file) là của bộ sinh, không suy rộng thành thực tế ngân hàng.
- **Kiểm định độc lập trong cùng bộ sinh**: tập test HI-Medium đã chạy một lần (Phase 8). Chưa có đánh giá trên dữ liệu ngân hàng thật hay bộ sinh khác. Toàn bộ giới hạn: [`Finguard/docs/fa2/FA_2.0_Limitations.md`](Finguard/docs/fa2/FA_2.0_Limitations.md).
- **Không có số dư tài khoản** → các chỉ báo chuyển tiếp là tổng hợp tiền vào / ra, không khẳng định "đồng tiền vào chính là đồng tiền ra".
- **Không phải bằng chứng pháp lý**: điểm rủi ro, SHAP và cụm mạng lưới là căn cứ hỗ trợ điều tra, không phải kết luận rửa tiền.
- **Thời hạn xử lý** trong quy trình là tham số cấu hình nội bộ; khi triển khai cần đối chiếu Luật Phòng, chống rửa tiền số 14/2022/QH15 (văn bản hợp nhất mới nhất) và văn bản hướng dẫn hiện hành.
- **QAOA** mới khả thi ở quy mô nhỏ (≈ 16 qubit) và chưa có lợi thế thực tế so với ILP — được trình bày như hướng thử nghiệm.
- FinGuard AI là **research prototype**, chưa sẵn sàng triển khai tại ngân hàng thật.

---

Giấy phép [MIT](LICENSE).
