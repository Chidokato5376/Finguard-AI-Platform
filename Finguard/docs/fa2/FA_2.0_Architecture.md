# FinGuard AI 2.0 — Kiến trúc

*Phiên bản prototype sau Phase 8 (29/11/2026). Đội CMET, AQ2026-111.*

## 1. Mục tiêu và phạm vi

FinGuard AI 2.0 là **công cụ hỗ trợ cán bộ phòng, chống rửa tiền (PCRT)**. Hệ thống làm các việc sau:
- chấm điểm rủi ro mọi giao dịch;
- phát hiện mẫu phân tán dòng tiền nhanh (Rapid Fund Dispersion);
- truy vết mạng lưới và tổng hợp bằng chứng;
- quản lý hồ sơ điều tra có con người quyết định;
- lập bản nháp báo cáo giao dịch đáng ngờ (STR).

Hệ thống **không** tự kết luận rửa tiền, không tự phê duyệt và không gửi báo cáo tới cơ quan nhà nước.

Dữ liệu là **IBM AMLWorld HI-Medium**: giao dịch ngân hàng **mô phỏng**, có nhãn rửa tiền. Hệ thống chưa được kiểm chứng trên dữ liệu ngân hàng thật.

## 2. Sơ đồ tầng

```
 ┌─────────────────────────────── Giao diện (Streamlit, prototype/) ───────────────────────────────┐
 │ Giám sát: Overview · Alert Center · Transaction Analysis                                         │
 │ Nghiệp vụ PCRT: Quy trình · Tiếp nhận · Hồ sơ vụ việc · Investigation Workspace · Báo cáo STR ·  │
 │                 Phân bổ hồ sơ (QAPE) · Quản trị & nhật ký                                        │
 │ Phân tích: Fraud Network · Explainable AI · Model Insights · Quantum Optimization · Data         │
 └───────────────┬───────────────────────────────┬───────────────────────────────┬─────────────────┘
                 │ đọc (gói dựng sẵn)             │ ghi qua dịch vụ (RBAC)         │
 ┌───────────────▼──────────────┐ ┌──────────────▼───────────────┐ ┌──────────────▼───────────────┐
 │ Phân tích & phát hiện        │ │ Quản lý hồ sơ (src/cases)    │ │ Báo cáo STR (src/reporting)  │
 │ GBDT (M0 web / M2s chọn)     │ │ CaseService · SQLite         │ │ builder · STRService · export│
 │ DRRE R7 (thử nghiệm)         │ │ 13 trạng thái · nhiều mắt    │ │ phiên bản · kiểm tra · ZIP   │
 │ SHAP · Network engine        │ │ nhật ký chỉ ghi thêm         │ │ nộp MÔ PHỎNG                 │
 │ (src/network)                │ └──────────────┬───────────────┘ └──────────────┬───────────────┘
 └───────────────┬──────────────┘                │                                │
                 │                ┌──────────────▼────────────────────────────────▼──────────────┐
                 │                │ QAPE (src/qape): cảnh báo → ca trực; hồ sơ → cán bộ           │
                 │                │ FIFO · ưu tiên · greedy · ILP · QUBO-SA · QAOA (thử nghiệm)   │
                 │                └──────────────────────────────────────────────────────────────┘
 ┌───────────────▼─────────────────────────── Dữ liệu & đặc trưng ─────────────────────────────────┐
 │ src/data: nạp AMLWorld · kiểm tra dữ liệu · chia theo thời gian 70/15/15 · tách ngày chèn muộn │
 │ src/data/scenarios: 17 mô-đun đặc trưng (không đọc nhãn), gồm base_strict (không phụ thuộc thứ │
 │ tự dòng cùng phút) và 4 mô-đun Rapid Fund Dispersion · cấu hình config/fa2_features.yaml        │
 └─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. Thành phần

| Thành phần | Mã | Cấu hình | Phase |
|---|---|---|---|
| Nạp & kiểm tra dữ liệu | `src/data/loaders.py`, `validation.py`, `preprocessing.py` | — | 1–2 |
| Đặc trưng | `src/data/scenarios/` (17 mô-đun, giao diện `compute(Stream)`) | `config/fa2_features.yaml` | 2 |
| Mô hình phát hiện | GBDT HistGradientBoosting (`scripts/phase3_benchmark.py`), DRRE (`src/drre/`) | `config/config.yaml` | 3 |
| Engine mạng lưới | `src/network/` (TemporalGraph CSR; FAN_IN, FAN_OUT, RELAY, GATHER_SCATTER, CHAIN; chỉ báo rủi ro mạng lưới) | `config/fa2_network.yaml` | 4 |
| Không gian điều tra | `prototype/investigation.py`, `views/investigation.py` | — | 5 |
| Quản lý hồ sơ | `src/cases/` (CaseService, SQLite 13 bảng) | `config/fa2_case_workflow.yaml` | 6 |
| Báo cáo STR | `src/reporting/` | `config/fa2_str_reporting.yaml` | 7 |
| Phân bổ nguồn lực | `src/qape/` (`case_allocation.py`) | `config/fa2_qape_cases.yaml` | 7 |
| Kiểm định | `scripts/phase8_*.py`, `src/simulation/` | `reports/phase_08_validation/test_protocol.md` | 8 |

## 4. Luồng dữ liệu chính

1. **Giao dịch** (CSV định dạng AMLWorld) → `load_amlworld`: định danh `B<ngân hàng>_<tài khoản>` → kiểm tra (`validate_raw_csv`) → chia theo thời gian.
2. **Đặc trưng:** tính tuần tự theo thời gian, chỉ dùng quá khứ, không đọc nhãn. Phiên bản strict tránh rò rỉ thứ tự dòng cùng phút (Phase 2).
3. **Chấm điểm** GBDT → phân vị → **mức** 🔴 / 🟡 theo ngưỡng chọn trên val.
4. **Engine mạng lưới** dựng đồ thị có hướng theo thời gian, tìm mẫu neo vào giao dịch bị cảnh báo, ra mạng con có mã ổn định.
5. **Cảnh báo** → hồ sơ (4 nguồn tiếp nhận) → phân công (có đề xuất QAPE) → điều tra (bằng chứng, SHAP, mạng lưới) → rà soát → phê duyệt → bản nháp STR → rà soát / phê duyệt báo cáo → xuất file → nộp mô phỏng → lưu trữ.

## 5. Nguyên tắc kiến trúc

- **Con người quyết định:** vai trò `system` chỉ tạo cảnh báo và hồ sơ ở trạng thái Mới. Mọi bước chuyển khác là `human_only`.
- **Kiểm quyền ở tầng xử lý:** quyền được kiểm trong dịch vụ, không chỉ ẩn nút trên giao diện. Giao diện chỉ là lớp hiển thị.
- **Chỉ ghi thêm:** các bảng sau có trigger chặn sửa / xóa:
  - `audit_log`, `case_status_history`, `approval_records`;
  - `str_report_versions`, `str_report_reviews`, `str_exports`.
- **Cấu hình thay cho mã cứng:** quy trình, ngưỡng mạng lưới, cấu trúc STR, tham số QAPE đều nằm trong YAML.
- **Không suy diễn:** bản nháp STR đánh dấu trường thiếu thay vì tự điền. Dữ liệu mô phỏng luôn được ghi nhãn.
- **Tách đánh giá:**
  - chọn mô hình trên val-chọn, báo cáo trên val-báo-cáo;
  - tập test dùng một lần theo giao thức đăng ký trước (Phase 8).

## 6. Triển khai

| Môi trường | Cách chạy |
|---|---|
| Máy local | `streamlit run Finguard/prototype/app.py`; CSDL hồ sơ `prototype/data/cases.sqlite` (biến `FINGUARD_CASE_DB`) |
| Streamlit Community Cloud | Main file `Finguard/prototype/app.py`; `requirements.txt` cạnh file chạy; `packages.txt` (phông DejaVu cho PDF) ở gốc repository |
| Gói dữ liệu web | `prototype/bundle/` (~35 MB + mạng lưới ~10 MB): khung 3 giờ val HI-Medium đã chấm điểm, mô hình, mạng con |

**Khi triển khai thật** (chưa làm):
- SSO / LDAP thay đăng nhập demo;
- PostgreSQL thay SQLite;
- kho nhật ký chỉ ghi thêm bên ngoài (WORM / SIEM);
- kênh nộp STR theo quy định NHNN, có ký số.
