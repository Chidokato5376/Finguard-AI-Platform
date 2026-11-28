# Audit Trail Design — FA 2.0 Phase 6 (Task 6)

## 1. Nội dung ghi

Mỗi thay đổi qua `CaseService` ghi vào `audit_log`, trong **cùng giao dịch CSDL** với chính thay đổi đó (thay đổi không thành thì không có nhật ký, và ngược lại):

| Cột | Ý nghĩa |
|---|---|
| `user_id` | Người thực hiện (kể cả `system` và `bootstrap` lúc khởi tạo) |
| `ts` | Thời điểm (ISO 8601, giây) |
| `case_id` | Hồ sơ (để trống với thao tác người dùng hay cảnh báo) |
| `action` | Hành động: create_case, start_assessment, assign, approve, merge, split, add_note, add_evidence, verify_note, link_alert, register_alert, create_user, change_role, set_active, reset_demo… |
| `field` | Trường bị đổi: `status`, `assignee_id`, `conclusion`, `findings`, `merged_into`, `users.<id>.role`… |
| `prev_value` / `new_value` | Giá trị **trước** và **sau** |
| `reason` | Lý do / nhận xét, bắt buộc với các quyết định |

Ghi theo **từng trường**: một lần phê duyệt sinh dòng `status: PENDING_APPROVAL → APPROVED` kèm lý do. Một lần phân công sinh dòng `assignee_id: — → u_inv1` và dòng `status: INITIAL_ASSESSMENT → ASSIGNED`.

Ngoài `audit_log` còn hai bảng chuyên biệt: `case_status_history` (vòng đời) và `approval_records` (quyết định của cấp có thẩm quyền).

## 2. Không sửa / xóa được

```sql
CREATE TRIGGER audit_no_update   BEFORE UPDATE ON audit_log           BEGIN SELECT RAISE(ABORT, 'audit_log chỉ được ghi thêm'); END;
CREATE TRIGGER audit_no_delete   BEFORE DELETE ON audit_log           BEGIN SELECT RAISE(ABORT, …); END;
CREATE TRIGGER history_no_update BEFORE UPDATE ON case_status_history BEGIN … END;
CREATE TRIGGER history_no_delete BEFORE DELETE ON case_status_history BEGIN … END;
CREATE TRIGGER approvals_no_change / approvals_no_delete ON approval_records …
```

- `CaseService` **không có** phương thức sửa hay xóa nhật ký.
- Ngay cả SQL viết tay trên kết nối của ứng dụng cũng bị chặn (có test). Đã kiểm trên CSDL web: lệnh `DELETE FROM audit_log` trả về lỗi "audit_log chỉ được ghi thêm".
- Ngoại lệ duy nhất: quản trị viên **đặt lại môi trường demo** bằng cách xóa cả tệp CSDL. Sự kiện `reset_demo` được ghi làm dòng đầu tiên của CSDL mới. Khi triển khai thật cần bỏ chức năng này, hoặc sao lưu nhật ký sang kho chỉ-ghi-thêm bên ngoài trước khi đặt lại.

## 3. Ai xem được

| Vai trò | Phạm vi |
|---|---|
| Rà soát, Lãnh đạo, Quản trị | Toàn hệ thống: trang **Quản trị & nhật ký**, lọc theo người, hành động, hồ sơ; tải CSV |
| Người xem được hồ sơ | Nhật ký của hồ sơ đó: tab **Lịch sử & nhật ký** |
| Khác | Không |

## 4. Ví dụ thật (CSDL web, 28/11/2026)

| Lúc | Người | Hành động | Trường | Trước | Sau | Lý do |
|---|---|---|---|---|---|---|
| 23:42:10 | u_inv1 | submit_review | status | INVESTIGATION_COMPLETED | PENDING_REVIEW | |
| 23:42:10 | u_rev | review_pass | status | PENDING_REVIEW | PENDING_APPROVAL | Đủ căn cứ, trình phê duyệt |
| 23:44:46 | u_mgr | approve | status | PENDING_APPROVAL | APPROVED | Đồng ý lập STR theo đề xuất của cán bộ điều tra |

## 5. Đề xuất khi triển khai thật

- Đồng bộ nhật ký sang kho chỉ-ghi-thêm bên ngoài (WORM storage / SIEM), kèm chuỗi băm giữa các bản ghi để phát hiện can thiệp ở cấp tệp.
- Đồng bộ thời gian (NTP) và lưu múi giờ.
- Thời hạn lưu trữ theo quy định nội bộ và pháp luật hiện hành về lưu trữ hồ sơ PCRT. Đây là tham số cần ngân hàng xác định.
