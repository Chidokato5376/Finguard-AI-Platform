# Reporting Test Report — FA 2.0 Phase 7

*Ngày 29/11/2026. `python -m pytest tests/test_str_reporting.py tests/test_qape_cases.py -v` → **28/28 đạt**. Kịch bản G của Phase 6 (`tests/test_case_service.py`) đã sửa để đi qua mô-đun STR. Toàn repo: **511/511 đạt** (483 của Phase 6 + 28 mới).*

## 1. Báo cáo STR — `tests/test_str_reporting.py` (17 test)

| Test | Task | Khẳng định |
|---|---|---|
| `test_chi_lap_ban_nhap_khi_ho_so_dang_lap_str` | 1 | Hồ sơ chưa duyệt kết luận STR → không tạo được bản nháp |
| `test_ban_nhap_du_11_nhom_va_danh_dau_thieu_khong_tu_dien` | 1 | Đủ 11 nhóm đúng thứ tự; 5 trường KYC / nhận định bắt buộc bị đánh dấu thiếu, giá trị `None` (không tự điền); mã hồ sơ, kết luận, kết quả điều tra lấy đúng từ hồ sơ; dòng tiền vào / ra tính đúng |
| `test_thieu_bang_chung_giao_dich_bi_danh_dau` | 1, 6 | Gói bằng chứng rỗng → nhóm giao dịch thiếu, kiểm tra bằng chứng không đạt; báo cáo không chứa nhãn của bộ dữ liệu |
| `test_chi_can_bo_duoc_phan_cong_lap_va_ai_khong_lap` | 1 | Hệ thống, cán bộ khác, rà soát, lãnh đạo không tạo được; không tạo báo cáo thứ hai cho cùng hồ sơ |
| `test_vong_duyet_day_du_va_nop_mo_phong` | 2 | Còn thiếu KYC → chặn trình rà soát; đủ → DRAFT → … → SUBMITTED_SIM (mã `SIM-…`) → ARCHIVED; hồ sơ tự chuyển REPORTED rồi CLOSED |
| `test_tra_ve_de_sua_tao_phien_ban_moi_va_phai_duyet_lai` | 2 | Đang rà soát không sửa được; trả về bắt buộc lý do; sửa tạo v3, v4; lượt rà soát cũ hết hiệu lực nên lãnh đạo không duyệt được trước khi rà soát lại; v1 giữ nguyên |
| `test_nhieu_mat_tren_bao_cao` | 2 | Người lập đổi sang vai trò rà soát vẫn không tự rà soát được; người rà soát đổi sang lãnh đạo vẫn không tự phê duyệt được; hệ thống, cán bộ khác, chi nhánh, quản trị không phê duyệt được |
| `test_ai_khong_co_buoc_nao` | 2 | `available_actions("system") == []`; hệ thống không sửa được |
| `test_phien_ban_va_luot_duyet_khong_sua_xoa_duoc` | 2, 6 | UPDATE / DELETE trên `str_report_versions`, `str_report_reviews`, `str_exports` đều bị trigger chặn; `audit_log` có đủ `str_*` |
| `test_khong_tao_phien_ban_khi_khong_doi` | 2 | Lưu lại nội dung y hệt → không sinh phiên bản rác |
| `test_kiem_tra_dinh_dang_va_do_dai` | 6 | Phát hiện số tiền âm, tiền tệ lạ, thời điểm sai, mã tài khoản sai, số định danh sai, mô tả quá ngắn; thiếu tệp đính kèm là cảnh báo |
| `test_kiem_tra_trang_thai_nguoi_phe_duyet_va_bam` | 6 | Sau phê duyệt: kiểm tra người phê duyệt, trạng thái, phiên bản đều đạt; băm nội dung khớp |
| `test_tep_bang_chung_bi_thay_doi_bi_phat_hien` | 6 | Tệp trong hồ sơ bị đổi băm → kiểm tra toàn vẹn không đạt |
| `test_xuat_docx_pdf_zip_gan_case_id` | 3 | PNG hợp lệ; DOCX có Case ID ở đầu trang, Mã báo cáo, phụ lục A–D, dòng «không phải mẫu biểu chính thức»; PDF hợp lệ; ZIP có manifest đúng Case ID / Report ID / băm, SHA-256 từng file khớp, tệp bằng chứng khớp băm trong hồ sơ |
| `test_mau_str_template` | 3 | Mẫu DOCX có đủ 11 tiêu đề nhóm |
| `test_nop_mo_phong_khong_mo_ket_noi_mang` | 2 | Chặn `socket.socket` / `create_connection` rồi chốt và nộp → vẫn thành công, tức là không có kết nối mạng nào |
| `test_ho_so_khong_tu_danh_dau_da_bao_cao` | 2 | `mark_reported` của hồ sơ bị khóa khi báo cáo chưa nộp (mô phỏng), không hiện trong danh sách hành động |

## 2. QAPE theo hồ sơ — `tests/test_qape_cases.py` (11 test)

| Test | Khẳng định |
|---|---|
| `test_uoc_tinh_theo_cau_hinh` | Giờ ước tính, độ phức tạp, điểm, khẩn cấp, quá hạn, bắt buộc đúng công thức cấu hình; giờ là bội số 0,5 |
| `test_alert_mandatory_giu_tuong_thich` | `Alert` cũ giữ quy tắc r ≥ 90; `mandatory` ghi đè được |
| `test_moi_phuong_phan_khong_vuot_quy_gio` | 5 phương pháp không vượt quỹ giờ của bất kỳ cán bộ nào |
| `test_ho_so_bat_buoc_luon_duoc_giao_tru_fifo` | Ưu tiên, greedy, ILP, QUBO-SA luôn giao đủ hồ sơ bắt buộc |
| `test_ilp_toi_uu_tren_lo_nho_va_khong_vuot_can_lp` | ILP chứng minh tối ưu ở lô 20; không phương pháp nào vượt ILP hay cận LP |
| `test_fifo_theo_thu_tu_den` | FIFO giao theo thứ tự nhận |
| `test_uu_tien_va_greedy` | Thiếu quỹ giờ thì ưu tiên hồ sơ «Cao» hơn hồ sơ «Thấp» đến trước |
| `test_bat_buoc_vuot_quy_gio_bao_infeasible` | Hồ sơ bắt buộc vượt quỹ giờ → ILP báo `infeasible`, nghiệm nới lỏng, chỉ số «thỏa ràng buộc» = sai |
| `test_qubo_sa_dung_lai_mo_dun_qape` | QUBO-SA chạy qua mô-đun QAPE cũ, không vượt quỹ giờ |
| `test_qaoa_bo_qua_lo_lon` | Lô > 6 hồ sơ → QAOA trả `skipped` |
| `test_chi_so_benchmark_day_du` | Có đủ chỉ số của Task 5 |

## 3. Kiểm thử giao diện

- **`streamlit.testing.AppTest`:** 8 trang × 5 người dùng (Lãnh đạo, Cán bộ điều tra 02, Rà soát, Chi nhánh, Quản trị), không lỗi.
  - Các trang: Báo cáo STR, Phân bổ hồ sơ, Hồ sơ vụ việc, Quy trình, Quản trị, Tiếp nhận, Investigation Workspace, Alert Center.
  - Dữ liệu minh họa tạo đủ 11 hồ sơ, trong đó CASE-00005 «Đang lập STR» có sẵn bản nháp `STR-00005-01` v1, còn CASE-00006…11 là hàng đợi chưa phân công.
- **Trình duyệt (29/11/2026, CSDL thử riêng, không đụng CSDL demo):**
  1. Cán bộ điều tra 02 mở bản nháp v1 (thiếu 5 trường KYC / nhận định), nhập dữ liệu **minh họa** rồi lưu: tạo v2, kiểm tra báo cáo «không có lỗi chặn».
  2. Cán bộ lập trình rà soát → Cán bộ rà soát «Rà soát đạt» → Trưởng phòng «Phê duyệt» → «Chốt bản» → «Nộp (MÔ PHỎNG)».
  3. Kết quả: báo cáo `SUBMITTED_SIM`, mã `SIM-STR-00005-01-…`; hồ sơ CASE-00005 tự chuyển `REPORTED`. `audit_log` có đủ chuỗi `str_create → str_edit → str_submit_for_review → str_review_pass → str_approve → str_mark_ready → str_submit_simulated → mark_reported`, kèm người và lý do.
  4. Xuất gói ZIP 175 KB, ghi `str_exports`. Đã xem lại bản PDF dựng từ báo cáo thật: tiếng Việt hiển thị đúng, có 11 nhóm, sơ đồ 11 tài khoản, phụ lục A–D.
  5. Trang Phân bổ hồ sơ, hàng đợi thật 7 hồ sơ (30,5 giờ / quỹ 53,6 giờ): ILP giao đủ 7 hồ sơ, tải 17,0/27,8 và 13,5/25,8 giờ. Bấm «Phân công» → 7 hồ sơ chuyển ASSIGNED; nhật ký ghi `u_mgr`, lý do «Theo đề xuất QAPE (ILP (PuLP/CBC)), đã xem xét».
- **Lỗi phát hiện khi chạy thử và đã sửa:**
  - Emoji 🔴 không có trong phông PDF → bỏ ký tự ngoài BMP khi xuất.
  - Nhãn bị cắt ở mép phải sơ đồ → tăng lề.
  - Định dạng ZIP bị ghi là «Gói» trong nhật ký xuất → đổi thành «ZIP».
  - Ô chỉ số trạng thái bị cắt chữ → chuyển trạng thái lên tiêu đề.
  - ILP chọn nghiệm lệch tải (9 so với 21,5 giờ) khi mọi hồ sơ đều vừa quỹ → thêm bước xếp lại cân tải, giữ nguyên tập hồ sơ và giá trị mục tiêu.

## 4. Tiêu chí nghiệm thu

| Tiêu chí | Kết quả |
|---|---|
| Có thể tạo bản nháp STR từ Case | ✅ `create_report` + nút trên giao diện (cán bộ được phân công) |
| Có cơ chế kiểm tra dữ liệu thiếu | ✅ Đánh dấu thiếu theo từng trường + 10 kiểm tra của Task 6, chặn chuyển bước |
| Có người rà soát và phê duyệt | ✅ Cán bộ lập → rà soát → lãnh đạo; nhiều mắt; trả về tạo phiên bản mới |
| Xuất được báo cáo | ✅ DOCX, PDF, ZIP (4 phụ lục + bằng chứng + manifest), gắn Case ID |
| QAPE có thể xử lý bài toán phân bổ Case | ✅ 6 phương pháp + cận LP; trang áp dụng phân công qua `CaseService` |
| Không gửi báo cáo thật tới cơ quan nhà nước | ✅ Không có mã mạng; test chặn socket; mã nộp `SIM-…` |
