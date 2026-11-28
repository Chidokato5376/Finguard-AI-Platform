# FA 2.0 — Khuyến nghị kiến trúc sau kiểm toán (Phase 1)

Nguyên tắc: **tái sử dụng tối đa** những gì đã kiểm chứng; không thay GBDT/DRRE trước khi có benchmark; mọi số mới tách rõ "nhãn thật" và "mô phỏng".

## 1. Kiến trúc đề xuất

```
                ┌──────────────── DỮ LIỆU (chỉ đọc) ────────────────┐
CSV gốc AMLWorld ─► validate (mới) ─► processed_* (đã có) ─► scenarios/store (đã có, 12 mô-đun)
  Patterns.txt ──► bảng tra vụ (attempt_id, kiểu, vai trò TK) — mới, file riêng, không ghi đè parquet
  accounts.csv ──► bảng thực thể (tùy chọn, lưu ý rò rỉ — xem §3)
                                   │
        ┌──────────────────────────┼─────────────────────────────┐
        ▼                          ▼                             ▼
 DETECTION ENGINE           NETWORK ENGINE (mới)          EXPLAINABILITY
 GBDT 28 (M0, đã có)        src/network/: đồ thị có hướng  SHAP TreeExplainer (đã có)
 + đặc trưng mới (M1–M2)    theo thời gian; FAN-IN/FAN-OUT; + bằng chứng mạng lưới
 + DRRE R7 (M3–M4, đã có)   chuỗi nguồn→trung gian→đích;
 → điểm giao dịch           mạng con có mã ổn định;
                            chỉ báo rủi ro mạng lưới
        └──────────────┬───────────┘
                       ▼
          ALERT  ─► CASE MANAGEMENT (nâng cấp cases.py → SQLite + RBAC tầng dịch vụ + máy trạng thái cấu hình)
                       │            └─ audit trail (chỉ ghi thêm, có giá trị cũ/mới)
                       ▼
          STR DRAFT (DOCX/PDF, phiên bản)    QAPE (đã có) nâng từ cảnh báo → hồ sơ
                       ▼
          Streamlit (giữ prototype/, thêm trang Network Engine, Timeline, Truy vết)
```

## 2. Tái sử dụng được gì

| Thành phần | Dùng lại | Ghi chú |
|---|---|---|
| Loader, tiền xử lý, chia tập | Nguyên trạng | Thêm bước validate + báo cáo chất lượng (Phase 2) |
| `src/data/scenarios/stream.py` (cửa sổ nhân quả nguyên, tìm nhị phân) | Nguyên trạng | Nền cho mọi đặc trưng RFD mới; đã chạy được 32 triệu dòng |
| Mô-đun fan_in, fan_out, gather_scatter, hub, temporal_windows | Làm điểm xuất phát | R1: cửa sổ 24 h không cải thiện trên HI-Small → cần cửa sổ dài hơn, đo lại |
| GBDT 28 + bảng xếp hạng + bootstrap | Làm M0 và khung benchmark | `scripts/leaderboard.py` |
| DRRE R7 + điểm đã lưu | Làm M3 (không train lại) | Điểm val/test chấm sẵn qua `stateful_scoring` |
| SHAP, `inference.py` | Nguyên trạng | |
| `cases.py` (4 luồng, 4 mắt, nhật ký) | Làm lõi nghiệp vụ | Thêm lớp lưu trữ SQLite, vai trò Reviewer/Admin, chuyển/gộp/tách |
| `src/qape/` | Nguyên trạng | Thêm mô hình chi phí theo hồ sơ + năng lực cán bộ |

## 3. Tối đa 15 đặc trưng mới đề xuất (đều tính được từ trường đã xác nhận)

Mọi cửa sổ dạng `[t−W, t)`, W cấu hình được (mặc định 7 ngày vì thời gian giữ tiền thực đo ở trung gian là 1–5 ngày). Số tiền quy USD bằng tỷ giá train.

| # | Tên đề xuất | Nhóm | Định nghĩa | Ghi chú khả thi |
|---|---|---|---|---|
| 1 | `fi_n_src_7d` | FAN-IN | Số người gửi khác nhau tới tài khoản gửi trong W | Mở rộng `fan_in` (đang 24 h) |
| 2 | `fi_in_usd_7d` | FAN-IN | Tổng USD tài khoản gửi nhận trong W | |
| 3 | `fi_in_hhi_7d` | FAN-IN | Chỉ số tập trung Herfindahl của dòng vào theo nguồn | Mới |
| 4 | `fo_n_dst_7d` | FAN-OUT | Số người nhận khác nhau trong W | Mở rộng `fan_out` |
| 5 | `fo_out_usd_7d` | FAN-OUT | Tổng USD chuyển đi trong W | |
| 6 | `fo_out_hhi_7d` | FAN-OUT | Herfindahl dòng ra theo đích | Mới |
| 7 | `rt_hold_first_in_7d` | Rapid transfer | Phút từ khoản nhận ĐẦU TIÊN trong W đến t | Bổ sung cho `mc_log_min_since_in` (khoản nhận gần nhất) |
| 8 | `rt_out_in_ratio_7d` | Rapid transfer | USD chuyển ra / USD nhận vào trong W (chỉ báo tổng hợp) | **Không** khẳng định cùng đồng tiền |
| 9 | `rt_n_out_since_last_in` | Rapid transfer | Số giao dịch ra kể từ khoản nhận gần nhất | |
| 10 | `rt_best_amount_match_7d` | Rapid transfer | Độ giống số tiền lớn nhất so với MỌI khoản nhận trong W | Mở rộng `mc_amt_sim_last_in` |
| 11 | `nw_is_intermediary_7d` | Intermediary | 1 nếu tài khoản vừa nhận vừa gửi trong W | |
| 12 | `nw_upstream_src_2hop_7d` | Intermediary | Số nguồn khác nhau ở bước −2 (người gửi của người gửi) | Tốn kém; cần giới hạn fanout |
| 13 | `nw_chain_depth_7d` | Multi-layer | Độ sâu chuỗi chuyển tiếp quá khứ dẫn tới tài khoản gửi (chặn 4) | Tốn kém; ứng viên cho Network Engine trước |
| 14 | `z_amount_usd_strict` | Behavioral | z-score số tiền theo USD, lịch sử `[t−W, t)` loại cùng phút | Sửa 2 vấn đề của `z_amount` (trộn tiền tệ, thứ tự cùng phút) |
| 15 | `ent_n_accounts` | Entity | Số tài khoản của thực thể sở hữu (accounts.csv) | ⚠ Ảnh chụp tĩnh — có thể chứa tài khoản mở sau t → rủi ro rò rỉ; chỉ thử sau khi kiểm tra |

Kỳ vọng thận trọng: R1 cho thấy đặc trưng FAN-IN/FAN-OUT 24 h **không** cải thiện AUPRC HI-Small (KTC chứa 0), còn mule_chain (chuyển tiếp) thì có. Giá trị lớn nhất của FAN-IN/FAN-OUT nhiều khả năng nằm ở **Network Engine** (giải thích, gom mạng lưới, hồ sơ) hơn là ở điểm giao dịch.

## 4. Danh sách thay đổi cho Phase 2

1. Thêm `src/data/validation.py`: kiểm tra 8 hạng mục (thiếu, trùng dòng, timestamp, số tiền, ID, kiểu, quan hệ, thứ tự) → `data_quality_report.md` mỗi lần chạy. Không ghi đè raw.
2. Tạo bảng tra vụ từ Patterns (`attempt_id`, kiểu, vai trò nguồn/trung gian/đích) lưu file riêng.
3. Thêm mô-đun kịch bản mới (đặc trưng 1–14) theo khuôn `scenarios/*.py` (`FEATURES`, `compute(Stream)`), cửa sổ lấy từ cấu hình, kèm test bất biến nhân quả như `test_scenarios.py`.
4. Đo ảnh hưởng thứ tự cùng phút của 18 đặc trưng gốc (HI-Small).
5. So sánh 28 / mới / kết hợp: tương quan, tỷ lệ thiếu/giá trị thay thế, phân phối, dư thừa, tầm quan trọng sơ bộ — **chỉ trên val-chọn**.
6. Cập nhật `config/config.yaml` cho khớp AMLWorld và cấu hình R7 thật (hoặc tách `config/amlworld.yaml`).

## 5. Rủi ro & giới hạn cần ghi trong FA 2.0

- Không có số dư ⇒ không ghép nối được chính xác "đồng tiền vào là đồng tiền ra"; mọi chỉ báo chuyển tiếp là **tổng hợp**.
- Dữ liệu mô phỏng (IBM); đặc tính bộ sinh (ACH 87% nhãn, đuôi dữ liệu, `is_fx`) không được suy rộng thành thực tế ngân hàng.
- Điểm rủi ro mạng lưới chưa có ground truth cấp mạng lưới đã hiệu chỉnh → chỉ gọi là **chỉ báo**, không gọi là xác suất.
- Không tuyên bố hệ thống sẵn sàng triển khai tại ngân hàng thật.
