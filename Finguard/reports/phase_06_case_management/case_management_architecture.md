# Case Management Architecture — FA 2.0 Phase 6

## 1. Mục tiêu

Biến FinGuard AI từ công cụ phát hiện cảnh báo thành **hệ thống hỗ trợ quản lý hồ sơ điều tra PCRT**:
- Hồ sơ đến từ 4 nguồn, không phải mọi hồ sơ đều do AI tạo.
- Hồ sơ đi qua một vòng đời có quy tắc chặt.
- Con người quyết định ở mọi bước quan trọng; AI không có đường nào để tự kết luận hay tự phê duyệt.
- Mọi thay đổi đều để lại dấu vết kiểm toán.

## 2. Kiến trúc

```
Streamlit (prototype/views/*)                       ── chỉ hiển thị & thu nhận thao tác
   │  Tiếp nhận hồ sơ · Hồ sơ vụ việc · Investigation Workspace · Alert Center · Quy trình · Quản trị & nhật ký
   ▼
prototype/cases.py                                  ── lớp nối: dịch vụ dùng chung (st.cache_resource), người dùng
   │                                                    đang đăng nhập, hồ sơ minh họa, bằng chứng từ dữ liệu thật
   ▼
src/cases/service.py  CaseService                   ── TẦNG XỬ LÝ DUY NHẤT được thay đổi dữ liệu
   │  • RBAC: vai trò người dùng (bảng users) × config/fa2_case_workflow.yaml
   │  • quy tắc chuyển trạng thái, trường bắt buộc, chỉ người được phân công
   │  • quy tắc cứng: AI không quyết định · nhiều mắt · 1 cảnh báo ↔ 1 hồ sơ mở
   │  • ghi audit_log (trước / sau / lý do) + case_status_history trong cùng giao dịch CSDL
   ▼
src/cases/db.py  SQLite (WAL, khóa ngoại bật)       ── 11 bảng nghiệp vụ + users + audit_log
                                                        trigger chặn UPDATE / DELETE trên audit_log,
                                                        case_status_history, approval_records
```

- **Cấu hình, không mã hóa cứng:** trạng thái, chuyển trạng thái, vai trò, quyền, nguồn, hạn xử lý (SLA) và mức ưu tiên đều nằm trong `config/fa2_case_workflow.yaml`. Đổi quy trình bằng cách sửa file này, hoặc trỏ biến `FINGUARD_CASE_WORKFLOW` sang file khác.
- **Lưu trữ:** `prototype/data/cases.sqlite`, có thể đổi bằng `FINGUARD_CASE_DB`. File không đưa lên git. Mỗi thao tác chạy trong một giao dịch CSDL, có khóa luồng (`RLock`) vì Streamlit chạy nhiều phiên song song.
- **Thay thế bản trước:** lưu trữ theo phiên của Phase 1–5 (từ điển trong `st.session_state`) đã được thay hoàn toàn. Hồ sơ giờ bền vững qua tải lại trang và dùng chung giữa người xem.

## 3. Tiếp nhận (Task 1)

| Nguồn | Mã | Ai được tạo | Trường đặc thù | Hạn xử lý |
|---|---|---|---|---|
| Chi nhánh / PGD chuyển thông tin | `BRANCH_REFERRAL` | Cán bộ Chi nhánh (chỉ nguồn này) và cán bộ PCRT | đơn vị chuyển, dấu hiệu tại quầy, mô tả | 3 ngày làm việc |
| Yêu cầu từ NHNN / Bộ Công an / cơ quan có thẩm quyền | `EXTERNAL_REQUEST` | cán bộ PCRT | cơ quan, số văn bản (`source_ref`), loại yêu cầu | theo văn bản |
| Phát hiện nội bộ (mô hình / quy tắc / FA Detection Engine) | `INTERNAL_DETECTION` | Hệ thống (chỉ nguồn này) và cán bộ PCRT | cảnh báo trong bảng `alerts`, mạng con Phase 4 | 3 ngày làm việc |
| Đơn vị nội bộ / cán bộ PCRT khởi tạo | `MANUAL_REFERRAL` | cán bộ PCRT | đơn vị đề nghị; gồm rà soát định kỳ | 10 ngày làm việc |

Mỗi hồ sơ có:
- Mã hồ sơ `CASE-xxxxx`, nguồn, ngày nhận, mức ưu tiên, mô tả.
- Cảnh báo liên quan (`case_alerts`), tài khoản (`case_accounts`), giao dịch (`case_transactions`, khóa ổn định).
- Trạng thái ban đầu `NEW`.

Hạn xử lý là **tham số cấu hình**, không phải quy định pháp lý.

## 4. Vòng đời, nhánh và vai trò

Xem `workflow_specification.md` (13 trạng thái, 18 bước chuyển, gộp / tách / chuyển cán bộ / đóng) và `role_permission_matrix.csv`.

## 5. Giao diện (Streamlit)

| Trang | Vai trò của Phase 6 |
|---|---|
| Quy trình nghiệp vụ | Vòng đời với số hồ sơ ở từng trạng thái, 4 nguồn, bảng quy tắc chuyển trạng thái, ma trận phân quyền, các quy tắc cứng |
| Tiếp nhận hồ sơ | 4 biểu mẫu theo nguồn; nguồn nội bộ ghi cảnh báo vào `alerts` và chặn tạo hồ sơ trùng cảnh báo |
| Hồ sơ vụ việc | Danh sách theo quyền xem; thanh tiến trình vòng đời; 8 tab (tổng quan, giao dịch, mạng lưới, SHAP, ghi chú & bằng chứng, quyết định & phê duyệt, dự thảo STR, lịch sử & nhật ký); thanh thao tác chỉ hiện hành động hợp lệ, có ô bắt buộc; công cụ quản lý: chuyển cán bộ, gộp, tách |
| Investigation Workspace | Mở / tạo hồ sơ từ cảnh báo hoặc mạng con; ghi chú và tệp đính kèm lưu vào CSDL |
| Quản trị & nhật ký (mới) | Người dùng và vai trò, nhật ký kiểm toán toàn hệ thống (lọc, tải CSV), cấu hình quy trình, số dòng từng bảng, đặt lại dữ liệu minh họa |

Đăng nhập demo: chọn người dùng ở thanh bên. Có 6 người dùng mặc định, mỗi vai trò một người, riêng cán bộ điều tra có 2 người.

## 6. Giới hạn

- Đăng nhập demo không có mật khẩu: chọn người dùng ở thanh bên. Khi triển khai thật cần SSO / LDAP; RBAC ở tầng xử lý giữ nguyên.
- SQLite phù hợp prototype và vài người dùng đồng thời. Khi triển khai thật cần CSDL máy chủ (PostgreSQL) với cùng lược đồ.
- "Gửi STR" là **mô phỏng** (`REPORTED`); không có kết nối tới hệ thống báo cáo của NHNN.
- Thao tác "Đặt lại dữ liệu minh họa" của quản trị viên xóa cả nhật ký. Thao tác này chỉ dành cho môi trường demo và được ghi làm sự kiện đầu tiên của CSDL mới.
