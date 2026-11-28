# Database Schema — FA 2.0 Phase 6 (Task 2)

*Định nghĩa: `src/cases/db.py` (SQLite, `PRAGMA foreign_keys = ON`, WAL). 13 bảng = 11 bảng nghiệp vụ theo đặc tả + `users` + `audit_log`.*

## 1. Sơ đồ quan hệ

```
users (user_id PK, name, role CHECK ∈ 6 vai trò, active)
  │1
  ├──────────────< cases.assignee_id, cases.created_by
  │
cases (case_id PK) ───┬──< case_alerts (case_id FK, alert_id FK) >── alerts (alert_id PK, tx_key UNIQUE)
  │  merged_into FK ──┤──< case_accounts (case_id FK, account_id)          PK (case_id, account_id)
  │  parent_case_id FK┤──< case_transactions (case_id FK, tx_key)          PK (case_id, tx_key)
  │                   ├──< case_assignments (assignment_id PK, case_id FK, assignee_id FK, assigned_by FK, ended_at)
  │                   ├──< investigation_notes (note_id PK, case_id FK, author_id FK, verified_by FK)
  │                   │        └──< investigation_evidence (evidence_id PK, case_id FK, note_id FK, sha256, content BLOB)
  │                   ├──< case_decisions (decision_id PK, case_id FK, stage ∈ {investigator, reviewer}, decided_by FK)
  │                   ├──< approval_records (approval_id PK, case_id FK, approver_id FK, decision CHECK)
  │                   └──< case_status_history (history_id PK, case_id FK, from_status, to_status, action, actor_id FK)
audit_log (audit_id PK, ts, user_id, case_id, action, field, prev_value, new_value, reason)   — không FK để ghi cả sự kiện hệ thống
```

## 2. Các bảng

| Bảng | Khóa chính | Khóa ngoại | Nội dung |
|---|---|---|---|
| `users` | `user_id` | — | Tên, vai trò (`CHECK`), trạng thái hoạt động |
| `cases` | `case_id` | `assignee_id`, `created_by` → users; `merged_into`, `parent_case_id` → cases | Nguồn (`CHECK` 4 giá trị), mã tham chiếu, chi tiết tiếp nhận (JSON), ngày nhận, hạn, ưu tiên, tiêu đề, mô tả, trạng thái, kết luận (`CHECK` STR / NO_STR), kết quả điều tra, mạng con gắn kèm (JSON), cờ minh họa |
| `alerts` | `alert_id` | — | Khóa giao dịch `UNIQUE`, tài khoản, thời điểm, số tiền, điểm, mức, mô hình |
| `case_alerts` | (`case_id`, `alert_id`) | → cases, alerts, users | Người và thời điểm liên kết |
| `case_accounts` | (`case_id`, `account_id`) | → cases | Vai trò tài khoản trong hồ sơ |
| `case_transactions` | (`case_id`, `tx_key`) | → cases | Khóa `gửi|nhận|YYYY-MM-DDTHH:MM|số tiền` (trùng khóa của engine Phase 4 và web) |
| `case_assignments` | `assignment_id` | → cases, users × 2 | Lịch sử phân công; dòng đang hiệu lực có `ended_at IS NULL` |
| `investigation_notes` | `note_id` | → cases, users × 2 | Loại, nội dung, cờ cần xác minh, người / lúc / kết quả xác minh, kết quả rà soát, căn cứ (JSON) |
| `investigation_evidence` | `evidence_id` | → cases, notes, users | Tên, kích thước, **SHA-256**, nội dung (BLOB) |
| `case_decisions` | `decision_id` | → cases, users | Kết luận của cán bộ điều tra và nhận xét của cán bộ rà soát |
| `approval_records` | `approval_id` | → cases, users | Phê duyệt / từ chối / trả lại / đóng / xác nhận đã báo cáo; **lý do bắt buộc** (`NOT NULL`) |
| `case_status_history` | `history_id` | → cases, users | Mỗi lần đổi trạng thái: từ, sang, hành động, người, lý do |
| `audit_log` | `audit_id` | — | Mọi thay đổi: người, lúc, hồ sơ, hành động, trường, **giá trị trước**, **giá trị sau**, lý do |

Chỉ mục: `cases(status)`, `cases(assignee_id)`, `audit_log(case_id)`, `case_status_history(case_id)`.

## 3. Quy tắc dữ liệu

| Quy tắc | Cách bảo đảm |
|---|---|
| Một hồ sơ chứa nhiều cảnh báo, nhiều tài khoản, nhiều giao dịch | Bảng liên kết nhiều-nhiều |
| Một cảnh báo chỉ thuộc tối đa **một hồ sơ đang mở** | `CaseService._link_alert`: từ chối và gợi ý gộp hồ sơ. Sau khi hồ sơ cũ đóng thì được liên kết lại |
| Cảnh báo không trùng | `alerts.tx_key UNIQUE`; `register_alert` không tạo lại cảnh báo đã có (idempotent) |
| Nhật ký, lịch sử trạng thái, bản ghi phê duyệt **không sửa / xóa được** | Trigger `BEFORE UPDATE / DELETE … RAISE(ABORT)` trên `audit_log`, `case_status_history`, `approval_records` |
| Toàn vẹn tham chiếu | `PRAGMA foreign_keys = ON` mỗi kết nối |
| Giá trị hợp lệ | `CHECK` cho vai trò, nguồn, kết luận, cấp quyết định, loại phê duyệt |

## 4. Chuyển sang CSDL máy chủ

Lược đồ dùng SQL chuẩn (trừ `AUTOINCREMENT` và cú pháp trigger), nên có thể chuyển sang PostgreSQL:
- `SERIAL` / `IDENTITY` thay `AUTOINCREMENT`.
- Trigger `plpgsql` thay `RAISE(ABORT)`, hoặc chỉ cấp quyền `INSERT` (không `UPDATE` / `DELETE`) cho vai trò ứng dụng trên các bảng chỉ-ghi-thêm.
