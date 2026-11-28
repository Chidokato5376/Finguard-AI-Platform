# Workflow Test Report — FA 2.0 Phase 6 (Task 7)

*Chạy ngày 28/11/2026: `python -m pytest tests/test_case_service.py -v` → **18/18 đạt** (1,0 s). Toàn repo: **483/483 đạt**. Mỗi test dùng CSDL SQLite riêng trong thư mục tạm.*

## 1. Tám kịch bản bắt buộc (A–H)

| # | Kịch bản | Test | Kết quả | Khẳng định chính |
|---|---|---|---|---|
| A | Hồ sơ tạo từ cảnh báo AI | `test_A_ho_so_tu_canh_bao_ai` | ✅ | Hệ thống ghi cảnh báo và tạo hồ sơ `INTERNAL_DETECTION` (NEW, có hạn theo SLA); hệ thống **không** bắt đầu được đánh giá; `available_actions("system") == []` |
| B | Hồ sơ từ yêu cầu của cơ quan nhà nước | `test_B_ho_so_tu_yeu_cau_co_quan_nha_nuoc` | ✅ | Lưu số văn bản và hạn theo văn bản; Cán bộ Chi nhánh không tạo được nguồn này |
| C | Cán bộ tạo thủ công | `test_C_can_bo_tao_thu_cong_khong_can_ai` | ✅ | `MANUAL_REFERRAL` không cần cảnh báo; Chi nhánh tạo được `BRANCH_REFERRAL` |
| D | Investigator hoàn thành và trình Reviewer | `test_D_E_F_G_…` | ✅ | NEW → … → PENDING_REVIEW, ghi quyết định cấp điều tra |
| E | Reviewer trả lại hồ sơ | (cùng test) | ✅ | Thiếu lý do → lỗi; có lý do → RETURNED |
| F | Investigator bổ sung và trình lại | (cùng test) | ✅ | resume → ghi chú bổ sung → kết luận lại → trình lại → rà soát đạt |
| G | Approver phê duyệt | (cùng test) | ✅ | APPROVED → lập STR → REPORTED (mô phỏng) → CLOSED; lịch sử đủ 15 trạng thái theo đúng thứ tự; bản ghi phê duyệt `[approve, mark_reported]`; quyết định `[investigator, reviewer, investigator, reviewer]` |
| H | Đóng hồ sơ không lập STR | `test_H_dong_khong_lap_str` | ✅ | Kết luận NO_STR được duyệt; «Bắt đầu lập STR» không có trong danh sách và bị chặn nếu gọi thẳng; `close_approved` → CLOSED |

## 2. Kiểm thử bổ sung

| Test | Kết quả | Khẳng định |
|---|---|---|
| `test_dong_ngay_o_danh_gia_ban_dau` | ✅ | Đóng sớm có lý do ở đánh giá ban đầu |
| `test_rbac_o_tang_xu_ly` | ✅ | Chi nhánh / Quản trị không phân công được; chỉ phân công được cho cán bộ điều tra; cán bộ không được giao không điều tra hay ghi chú được; không bỏ qua được bước rà soát; Rà soát, Quản trị, cán bộ điều tra và hệ thống đều **không** phê duyệt được |
| `test_nguoi_ket_luan_khong_tu_ra_soat_ke_ca_khi_doi_vai_tro` | ✅ | Đổi vai trò người kết luận thành Rà soát vẫn không tự rà soát được; đổi người rà soát thành Lãnh đạo vẫn không tự phê duyệt được |
| `test_khong_co_duong_nao_de_ai_phe_duyet` | ✅ | Mọi bước chuyển đều `human_only`; `system` không nằm trong vai trò của approve / reject / close / report / kết luận; ở PENDING_APPROVAL hệ thống không có hành động nào |
| `test_quan_tri_khong_xu_ly_ho_so_va_khong_tu_doi_vai_tro` | ✅ | Quản trị không tạo hồ sơ, không tự đổi vai trò; Lãnh đạo không quản lý người dùng |
| `test_canh_bao_chi_thuoc_mot_ho_so_dang_mo` | ✅ | Tạo hồ sơ thứ hai cùng cảnh báo → lỗi gợi ý gộp; sau khi hồ sơ đầu đóng thì liên kết lại được |
| `test_chuyen_can_bo` | ✅ | Bắt buộc lý do; phân công cũ được đóng; cán bộ cũ mất quyền |
| `test_gop_ho_so_trung` | ✅ | Chỉ Lãnh đạo gộp được; tài khoản, giao dịch, cảnh báo chuyển sang; source CLOSED với `merged_into`; không gộp lại được hồ sơ đã đóng |
| `test_tach_ho_so` | ✅ | Không tách được mục không thuộc hồ sơ; hồ sơ con có `parent_case_id`; mục được chuyển |
| `test_ghi_chu_bang_chung_xac_minh` | ✅ | SHA-256 và kích thước tệp; đọc lại đúng nội dung; xác minh một lần |
| `test_quyen_xem_ho_so` | ✅ | Cán bộ điều tra khác không thấy và không mở được hồ sơ; Rà soát thấy |
| `test_nhat_ky_co_gia_tri_truoc_sau_va_khong_sua_xoa_duoc` | ✅ | Có dòng `status NEW → INITIAL_ASSESSMENT`, `assignee_id — → u_inv1`, `APPROVED` kèm lý do; UPDATE / DELETE trên 3 bảng chỉ-ghi-thêm đều bị chặn; cán bộ điều tra không xem được nhật ký toàn hệ thống |
| `test_du_lieu_ben_vung_qua_lan_mo_lai` | ✅ | Mở lại CSDL vẫn còn hồ sơ và 7 người dùng |

## 3. Kiểm thử giao diện

- `streamlit.testing.AppTest`: 7 trang (app, Quy trình, Tiếp nhận, Hồ sơ vụ việc, Alert Center, Investigation Workspace, Quản trị) × 4 người dùng (Lãnh đạo, Cán bộ điều tra, Chi nhánh, Quản trị) → **không lỗi**.
- `tests/test_investigation.py` (4 test giao diện) chạy trên dịch vụ mới.
- Trình duyệt (28/11/2026): đăng nhập Trưởng phòng PCRT, mở CASE-00004 (Chờ phê duyệt), nhập lý do, Phê duyệt → thông báo «Đã phê duyệt». CSDL ghi `approval_records` và `audit_log` đúng người, giá trị trước / sau và lý do; `DELETE FROM audit_log` bị chặn.

## 4. Tiêu chí nghiệm thu

| Tiêu chí | Kết quả |
|---|---|
| Tạo và quản lý được hồ sơ | ✅ |
| Liên kết được cảnh báo, tài khoản, giao dịch | ✅ |
| Phân công được cán bộ | ✅ (kèm chuyển cán bộ) |
| Kiểm soát được quyền | ✅ ở tầng xử lý, có test |
| Thực hiện được vòng điều tra, rà soát, phê duyệt | ✅ kịch bản D–G |
| Có nhật ký kiểm toán | ✅ trước / sau / lý do, chỉ ghi thêm |
| Không có đường nào để AI tự phê duyệt báo cáo | ✅ `test_khong_co_duong_nao_de_ai_phe_duyet` |
