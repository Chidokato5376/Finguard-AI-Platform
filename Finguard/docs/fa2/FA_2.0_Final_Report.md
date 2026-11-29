# FinGuard AI 2.0 — Báo cáo cuối (Phase 8: kiểm định tổng thể & tích hợp sản phẩm)

*29/11/2026 · Đội CMET (AQ2026-111) · Dữ liệu: IBM AMLWorld HI-Medium — giao dịch **mô phỏng** có nhãn.*

## 1. Tóm tắt

FinGuard AI 2.0 là prototype hỗ trợ cán bộ PCRT, đi hết quy trình **phát hiện → truy vết mạng lưới → tổng hợp bằng chứng → hồ sơ → điều tra → rà soát → phê duyệt → bản nháp STR → xuất báo cáo**. Con người quyết định ở mọi bước, và hệ thống không gửi gì ra ngoài.

| Hạng mục | Kết quả chính |
|---|---|
| Kiểm định độc lập | Tập test HI-Medium (4,6 triệu GD, 4.580 dương) chạy **một lần** theo giao thức đăng ký trước, 5 seed |
| Mô hình chính M2s | AUPRC test **0,523 ± 0,005**, ROC-AUC 0,986, Precision@1000 0,948; 🔴 P 69,5% / R 44,1%; phát hiện **94,9%** số vụ có kiểu hình |
| Đặc trưng mạng lưới FA 2.0 | +0,030 AUPRC test, KTC 95% [+0,020; +0,042] |
| Mô hình web cũ M0 | AUPRC test 0,555, nhưng nhờ rò rỉ thứ tự dòng cùng phút; với vụ hoàn toàn mới, M0 85,9% so với M2s 91,5%. **Web đã chuyển sang M2s** (29/11/2026, sau Phase 8) |
| Đầu-cuối | 14 bước, từ giao dịch thô đến đóng hồ sơ, chạy thông trên dữ liệu MÔ PHỎNG (có test) |
| Bảo mật | RBAC ở tầng xử lý, nhiều mắt, nhật ký chỉ ghi thêm; 9 test bảo mật mới |
| Độ bền engine | Rõ phạm vi phát hiện: ≥ 5 đối tác, giữ tiền < 72 giờ; chuỗi nhiều nhánh chỉ dựng lại một phần (giới hạn đã ghi) |
| Kiểm thử | **522 test đạt** (511 trước Phase 8 + 2 đầu-cuối + 9 bảo mật) |

## 2. Task 1–3 — Kiểm định mô hình, nhiều seed, ablation

Chi tiết ở `FA_2.0_Model_Evaluation.md`.

| Mô hình | AUPRC val-báo-cáo (5 seed) | AUPRC test (5 seed) | F1 🔴 test |
|---|---|---|---|
| base18s (GBDT only) | 0,355 ± 0,008 | 0,309 ± 0,010 | 0,337 |
| M0s (+ kịch bản) | 0,521 ± 0,003 | 0,493 ± 0,006 | 0,519 |
| M0s+RT | 0,517 ± 0,006 | 0,497 ± 0,006 | 0,520 |
| **M2s (+ mạng lưới, chọn)** | **0,537 ± 0,006** | **0,523 ± 0,005** | **0,540** |
| M4s (đầy đủ RFD) | 0,539 ± 0,003 | 0,526 ± 0,004 | 0,545 |
| M0 (web cũ, có rò rỉ) | 0,582 ± 0,012 | 0,555 ± 0,014 | 0,578 |
| M0s ⊕ DRRE R7 | 0,542 ± 0,003 | không đánh giá | — |

**Phát hiện cần lưu ý:**
- **Ngưỡng 🟡 bị lệch:** nhắm recall 70% trên val nhưng chỉ đạt 64,5% trên test. Cần hiệu chỉnh ngưỡng định kỳ.
- **UNSPECIFIED:** 40% giao dịch dương, recall chỉ 27%.

## 3. Task 4 — Quy trình đầu-cuối

`scripts/phase8_e2e.py`, `tests/test_e2e_workflow.py`. Dữ liệu **MÔ PHỎNG**: 6.000 giao dịch nền + kịch bản A (gom-tỏa) + B (chuỗi 3 tầng); 6.028 giao dịch.

| # | Bước | Thành phần | Kết quả | Thời gian |
|---|---|---|---|---|
| 1 | Transaction ingestion | `load_amlworld` (CSV định dạng IBM) | 6.028 GD | 0,07 s |
| 2 | Data validation | `validate_raw_csv` | 0 kiểm tra FAIL | 0,05 s |
| 3 | Feature generation | 7 mô-đun (42 cột M2s) | đủ 42 cột | 0,05 s |
| 4 | AI detection | GBDT M2s, ngưỡng cố định từ val | 1.132 cảnh báo (441 🔴) | 0,02 s |
| 5 | Graph pattern detection | `src/network` (neo cảnh báo) | 933 mạng con (5 loại) | 1,1 s |
| 6 | Alert generation | `register_alert` | 20 cảnh báo ghi CSDL | 0,01 s |
| 7 | Case creation | `create_case` (system, INTERNAL_DETECTION) | CASE-00001 | 0,01 s |
| 8 | Case assignment | Lãnh đạo: đánh giá ban đầu → phân công | | < 0,01 s |
| 9 | Investigation | ghi chú, đính kèm (SHA-256), kết luận STR | | < 0,01 s |
| 10 | Human review | Rà soát đạt | | < 0,01 s |
| 11 | Approval | Lãnh đạo phê duyệt | | < 0,01 s |
| 12 | STR draft generation | `create_report` + KYC minh họa (v2) | | 0,03 s |
| 13 | Report export | DOCX 106 KB, PDF 130 KB, ZIP 312 KB | | 3,2 s |
| 14 | Case closure | nộp mô phỏng → lưu trữ | Hồ sơ CLOSED, báo cáo ARCHIVED, 26 dòng nhật ký | < 0,01 s |

**Phát hiện:** mô hình học trên AMLWorld cảnh báo 19% giao dịch nền mô phỏng, nhưng chỉ 5/28 giao dịch của mẫu bơm vào. Đây là **lệch phân bố**: dữ liệu nền mô phỏng khác AMLWorld (tài khoản rất mới, mật độ giao dịch cao). Phép thử đầu-cuối chứng minh **các bước nối được với nhau**; chất lượng phát hiện được đo trên test có nhãn (§2). Triển khai trên dữ liệu mới bắt buộc phải học lại và hiệu chỉnh lại.

## 4. Task 5 — Bảo mật & kiểm soát truy cập

| Kiểm tra | Bằng chứng (test) |
|---|---|
| RBAC | `test_case_service.py::test_rbac_o_tang_xu_ly`, `test_str_reporting.py::test_nhieu_mat_tren_bao_cao`; quyền kiểm ở `CaseService._check` / `STRService._check`, không chỉ trên giao diện |
| Truy cập trái phép | `test_security_access.py`: cán bộ khác / chi nhánh không xem được hồ sơ, tệp bằng chứng, báo cáo, nhật ký |
| Sửa trái phép | tài khoản bị khóa, người dùng không tồn tại, chi nhánh sửa hồ sơ, lãnh đạo quản lý người dùng → đều bị chặn; AI không có bước nào (`test_khong_co_duong_nao_de_ai_phe_duyet`, `test_ai_khong_co_buoc_nao`) |
| Nhật ký kiểm toán | trigger chặn UPDATE / DELETE trên 6 bảng (`test_nhat_ky_…`, `test_phien_ban_va_luot_duyet_khong_sua_xoa_duoc`) |
| Quyền riêng tư dữ liệu | CSDL hồ sơ, dữ liệu, mô hình Phase 3 / 8 không nằm trong git (`test_khong_dua_csdl_ho_so_va_du_lieu_len_git`); dữ liệu là mô phỏng, KYC chỉ do cán bộ nhập |
| Kiểm tra đầu vào | SQL dùng tham số (chuỗi `'); DROP TABLE` được lưu nguyên văn), danh mục nguồn / ưu tiên / kết luận đóng; trường KYC có mẫu định dạng; đầu vào chạy thử trên web được kiểm và đánh dấu dòng lỗi (`inference.validate`) |
| Xử lý lỗi | lỗi nghiệp vụ trả thông báo rõ, giao dịch CSDL không để lại thay đổi dở dang (`test_loi_nghiep_vu_…`) |

**Còn thiếu khi triển khai thật:**
- xác thực thật (SSO / LDAP);
- mã hóa CSDL và tệp bằng chứng khi lưu;
- giới hạn kích thước tệp tải lên ở tầng dịch vụ;
- kho nhật ký bên ngoài.

## 5. Task 6 — Hiệu năng

`scripts/phase8_performance.py` → `reports/phase_08_validation/performance.json`. Đo ngày 29/11/2026, laptop i7-13620H, **cắm sạc**, một tiến trình. Khi chạy pin, máy chậm khoảng 4 lần.

| Hạng mục | Phép đo | Kết quả |
|---|---|---|
| Data processing | 7 mô-đun đặc trưng của M2s (38 cột) trên 500.000 GD val | 3,6 s (7,1 µs / GD) |
| | Toàn bộ 17 mô-đun trên 31,9 triệu GD HI-Medium (Phase 2) | 517 s |
| Model inference | GBDT M2s, lô 1 triệu GD | 2,0 s (2,0 µs / GD); test: 2,5 µs / GD |
| | Một giao dịch đơn lẻ | 1,2 ms |
| Graph construction | Khung web 3 giờ (228.959 cạnh) / cả val (4,69 triệu cạnh) | 0,7 s / 9,2 s |
| Network analysis | Khung web 3 giờ → 116 mạng con / cả val → 11.455 mạng con | 0,4 s / 30,3 s (FAN-OUT 11,4 s, RELAY 8,1 s, FAN-IN 6,6 s) |
| Case retrieval | CSDL 500 hồ sơ: liệt kê toàn bộ / mở một hồ sơ đầy đủ | 4,9 ms / 0,06 ms |
| Report generation | Báo cáo STR 200 giao dịch: sơ đồ PNG / DOCX / PDF / ZIP | 0,02 / 0,62 / 0,84 / 0,02 s (103 / 128 / 304 KB) |
| Application loading | Lần đầu (nạp gói, mô hình) / lần sau (AppTest) | app 4,8 / 0,4 s; Investigation Workspace 5,9 / 0,7 s; Hồ sơ vụ việc 1,6 / 1,5 s; Phân bổ hồ sơ 1,0 / 0,3 s; Báo cáo STR 0,2 / 0,2 s; Alert Center 0,2 / 0,2 s |
| Đầu-cuối (dữ liệu mô phỏng, 6.028 GD) | 14 bước | ~3 s, trong đó xuất báo cáo 2,1 s, mạng lưới 0,7 s |

**Nhận xét:**
- Suy luận GBDT đủ nhanh để chấm thời gian thực (micro-giây mỗi giao dịch).
- Phân tích mạng lưới trên 4,7 triệu cạnh mất khoảng 40 s, phù hợp chạy theo lô (ví dụ mỗi giờ).
- Nút cổ chai khi mở rộng: tính đặc trưng tuần tự trên toàn lịch sử, và FAN-OUT / RELAY viết bằng vòng lặp Python.

## 6. Task 7 — Kịch bản demo

Xem `FA_2.0_Demo_Guide.md`.

| Kịch bản | Dữ liệu | Ghi nhãn |
|---|---|---|
| A — gom rồi tỏa qua tài khoản trung gian | `GS-A8AC9F5977` (6 nguồn → trung gian → 7 đích) | AMLWorld — dữ liệu mô phỏng của IBM; bản tổng hợp `SP.fan_in_fan_out` là MÔ PHỎNG |
| B — chuỗi nhiều tầng, chuyển tiếp nhanh, nhiều đường đi | `CH-47ABE039E4` (7 tầng, 14 tài khoản) | như trên; bản tổng hợp `SP.layered_chain` |
| C — yêu cầu từ cơ quan bên ngoài → điều tra → trình phê duyệt | CASE-00003 (EXTERNAL_REQUEST, văn bản minh họa) | Hồ sơ demo |

## 7. Tiêu chí nghiệm thu FA 2.0

| Tiêu chí | Đạt | Bằng chứng |
|---|---|---|
| Detection Engine chạy ổn định | ✅ | 5 seed, độ lệch chuẩn AUPRC test 0,005; thứ tự cấu hình giữ nguyên ở mọi seed |
| Phát hiện Rapid Fund Dispersion trong phạm vi dữ liệu hỗ trợ | ✅ (có phạm vi) | Đặc trưng RFD +0,030 AUPRC test; engine phát hiện FAN-IN / FAN-OUT / gom-tỏa trong phạm vi cấu hình; chuỗi nhiều nhánh một phần (Limitations §3) |
| Truy vết mạng lưới | ✅ | Investigation Workspace: truy vết xuôi / ngược, mạng lưới tương tác (Phase 5) |
| Evidence Summary | ✅ | Tóm tắt bằng chứng 8 mục, tách quan sát được / suy luận (Phase 5) |
| Case Management | ✅ | Phase 6: 13 trạng thái, 4 nguồn, gộp / tách / chuyển cán bộ |
| Human Review & Approval | ✅ | Nhiều mắt trên hồ sơ và báo cáo; AI không quyết định |
| STR Draft Support | ✅ | Phase 7: 11 nhóm, đánh dấu thiếu, phiên bản, xuất DOCX / PDF / ZIP |
| Audit Trail | ✅ | Trước / sau / lý do; 6 bảng chỉ ghi thêm |
| Kiểm định mô hình độc lập phù hợp | ✅ | Test một lần, đăng ký trước, khóa, 5 seed, KTC — trong phạm vi bộ dữ liệu mô phỏng AMLWorld |
| Demo toàn bộ quy trình từ phát hiện đến bản nháp báo cáo | ✅ | Demo Guide A / B / C; đầu-cuối 14 bước |

**Kết luận:** FA 2.0 đạt các tiêu chí **ở mức prototype trên dữ liệu mô phỏng**. FA 2.0 **chưa** sẵn sàng vận hành tại ngân hàng: cần dữ liệu thật, xác thực thật, CSDL máy chủ, mẫu STR chính thức và kênh nộp theo quy định (`FA_2.0_Limitations.md`).

## 8. Việc đề xuất tiếp theo (ưu tiên)

1. ~~Chuyển web sang M2s~~: **đã làm** sau Phase 8. Gói web dựng lại với 42 cột, điểm hệ thống = phân vị M2s, ngưỡng chọn trên val-chọn, SHAP và chạy thử trực tiếp trên M2s, gói mạng lưới neo theo cảnh báo của M2s; DRRE R7 không còn trong điểm.
2. **Engine mạng lưới:** nối khoản ra với mọi khoản vào trong cửa sổ giữ tiền (khớp số tiền) để dựng đủ chuỗi nhiều nhánh; đánh giá lại trên val.
3. **Phân tích lỗi UNSPECIFIED** (40% dương).
4. **Đánh giá độc lập** trên HI-Large / LI-Medium; hiệu chỉnh ngưỡng theo thời gian.
5. **Học lại DRRE** trên cột strict nếu muốn giữ hướng học sâu.
