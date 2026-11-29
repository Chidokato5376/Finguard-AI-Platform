# FinGuard AI 2.0 — Tài liệu quy trình nghiệp vụ

*Nguồn sự thật: `config/fa2_case_workflow.yaml` (hồ sơ), `config/fa2_str_reporting.yaml` (báo cáo STR), `config/fa2_qape_cases.yaml` (phân bổ). Chi tiết: `reports/phase_06_case_management/workflow_specification.md`, `reports/phase_07_str_qape/str_reporting_specification.md`.*

## 1. Vai trò

| Vai trò | Người dùng demo | Làm được |
|---|---|---|
| Cán bộ Chi nhánh / PGD | `u_branch` | Chuyển thông tin đáng ngờ (nguồn BRANCH_REFERRAL); xem hồ sơ mình chuyển |
| Cán bộ điều tra | `u_inv1`, `u_inv2` | Đánh giá ban đầu, điều tra hồ sơ được giao, kết luận, lập và sửa bản nháp STR |
| Cán bộ rà soát | `u_rev` | Rà soát kết luận hồ sơ và bản nháp STR, trả về khi thiếu |
| Lãnh đạo PCRT | `u_mgr` | Phân công (kể cả theo đề xuất QAPE), phê duyệt / từ chối, chốt và nộp (mô phỏng) STR, gộp hồ sơ |
| Quản trị hệ thống | `u_admin` | Người dùng & vai trò, xem nhật ký; **không** xử lý hồ sơ |
| Hệ thống FinGuard | `system` | Ghi cảnh báo, tạo hồ sơ nguồn phát hiện nội bộ ở trạng thái Mới. **Không** quyết định |

**Nhiều mắt:**
- người kết luận ≠ người rà soát ≠ người phê duyệt, trên cùng hồ sơ và cùng báo cáo;
- quy tắc dựa trên lịch sử thao tác, nên vẫn đúng khi người đó được đổi vai trò.

## 2. Bốn nguồn tiếp nhận

| Nguồn | Ví dụ | Hạn xử lý (tham số cấu hình) |
|---|---|---|
| `BRANCH_REFERRAL` | Giao dịch viên thấy dấu hiệu tại quầy | 3 ngày làm việc |
| `EXTERNAL_REQUEST` | Văn bản của NHNN, Bộ Công an, cơ quan có thẩm quyền | theo văn bản |
| `INTERNAL_DETECTION` | Cảnh báo của mô hình / engine mạng lưới | 3 ngày làm việc |
| `MANUAL_REFERRAL` | Rà soát định kỳ, đơn vị nội bộ | 10 ngày làm việc |

## 3. Vòng đời hồ sơ

```
NEW → INITIAL_ASSESSMENT → ASSIGNED → UNDER_INVESTIGATION ⇄ PENDING_INFO → INVESTIGATION_COMPLETED
  → PENDING_REVIEW → PENDING_APPROVAL → APPROVED ─ STR ──► STR_DRAFTING → REPORTED → CLOSED
        │ (trả lại) ▲          │ (từ chối / trả lại)          └ NO_STR ──► CLOSED
        └──► RETURNED ─────────┘
NEW / INITIAL_ASSESSMENT ─ đóng, không cần điều tra (có lý do) ─► CLOSED
```

- **Nhánh đặc biệt:** chuyển cán bộ, gộp hồ sơ trùng, tách hồ sơ. Đều cần lý do và đều ghi nhật ký.
- **Một cảnh báo** chỉ thuộc tối đa một hồ sơ đang mở.
- **Chặn từ Phase 7:** `REPORTED` và `CLOSED` sau STR chỉ đạt được qua mô-đun STR, khi báo cáo đã được duyệt và nộp mô phỏng.

## 4. Vòng đời báo cáo STR

```
DRAFT → UNDER_REVIEW → PENDING_APPROVAL → APPROVED → READY_FOR_SUBMISSION → SUBMITTED_SIM → ARCHIVED
  ▲          │                  │
  └──────────┴──────────────────┘  trả về để sửa (lý do) → phiên bản mới → duyệt lại từ đầu
```

1. **Tạo bản nháp:** cán bộ được giao tạo khi hồ sơ ở «Đang lập STR». Bản nháp có 11 nhóm thông tin; trường thiếu được đánh dấu.
2. **Chỉnh sửa:** cán bộ sửa ở «Bản nháp», mỗi lần lưu là một phiên bản (SHA-256).
3. **Kiểm tra báo cáo:** 10 kiểm tra chặn các bước trình, rà soát, phê duyệt, chốt, nộp.
4. **Xuất file:** DOCX, PDF, ZIP gắn Case ID.
5. **Nộp mô phỏng:** sinh mã `SIM-…`; hồ sơ tự chuyển «Đã báo cáo».
6. **Lưu trữ:** báo cáo lưu trữ thì hồ sơ đóng.

## 5. Phân bổ hồ sơ (QAPE)

1. Lãnh đạo mở **Phân bổ hồ sơ (QAPE)**. Trang hiện hàng đợi các hồ sơ Mới / Đánh giá ban đầu, kèm giờ ước tính, độ phức tạp, mức khẩn cấp và cờ bắt buộc.
2. Chỉnh quỹ giờ cán bộ nếu cần, rồi chạy so sánh 6 phương pháp.
3. Chọn phương án và bấm **Phân công**. Hệ thống gọi `start_assessment` (nếu hồ sơ còn Mới) và `assign` dưới tên lãnh đạo, kèm lý do «Theo đề xuất QAPE (…)».

## 6. Nhật ký kiểm toán

Mỗi thay đổi ghi: người, lúc, hồ sơ, hành động, trường, giá trị trước, giá trị sau, lý do. Nhật ký không sửa / xóa được.

| Vai trò | Xem được |
|---|---|
| Rà soát, Lãnh đạo, Quản trị | Toàn hệ thống (trang Quản trị & nhật ký, tải CSV) |
| Người xem được hồ sơ | Nhật ký của hồ sơ đó |

## 7. Ánh xạ bốn luồng nghiệp vụ ban đầu

| Luồng (yêu cầu của nhóm) | Trong hệ thống |
|---|---|
| 1 · Chi nhánh phát hiện → PCRT điều tra → STR → lãnh đạo duyệt → gửi NHNN | `BRANCH_REFERRAL` → vòng đời hồ sơ → STR → nộp **mô phỏng** |
| 2 · Yêu cầu của NHNN / Bộ Công an → tiếp nhận → phân công → điều tra | `EXTERNAL_REQUEST` (số văn bản, hạn theo văn bản) → … |
| 3 · Mô hình chấm điểm → cán bộ đánh giá | `INTERNAL_DETECTION` từ Alert Center / Investigation Workspace → … |
| 4 · Rà soát định kỳ | `MANUAL_REFERRAL` |
