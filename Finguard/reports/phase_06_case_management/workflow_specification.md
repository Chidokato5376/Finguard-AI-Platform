# Workflow Specification — FA 2.0 Phase 6 (Tasks 3 & 5)

*Nguồn sự thật: `config/fa2_case_workflow.yaml`. Đoạn dưới đây mô tả cấu hình đang dùng.*

## 1. Trạng thái (13)

| Mã | Nhãn | Kết thúc |
|---|---|---|
| NEW | Mới | |
| INITIAL_ASSESSMENT | Đánh giá ban đầu | |
| ASSIGNED | Đã phân công | |
| UNDER_INVESTIGATION | Đang điều tra | |
| PENDING_INFO | Chờ bổ sung thông tin | |
| INVESTIGATION_COMPLETED | Hoàn tất điều tra | |
| PENDING_REVIEW | Chờ rà soát | |
| PENDING_APPROVAL | Chờ phê duyệt | |
| APPROVED | Đã phê duyệt | |
| RETURNED | Bị từ chối / Trả lại | |
| STR_DRAFTING | Đang lập STR | |
| REPORTED | Đã báo cáo (mô phỏng) | |
| CLOSED | Đã đóng | ✓ |

## 2. Luồng xét duyệt có con người (Task 5)

```
Tiếp nhận (4 nguồn) → NEW
  ─start_assessment──► INITIAL_ASSESSMENT ─close_no_action──► CLOSED            (đóng sớm, cần lý do)
  ─assign (Lãnh đạo)─► ASSIGNED
  ─start_investigation (cán bộ được giao)─► UNDER_INVESTIGATION ◄─info_received── PENDING_INFO
                                                │ └─request_info (lý do)──────────► PENDING_INFO
  ─complete_investigation (kết luận STR/NO_STR + kết quả)─► INVESTIGATION_COMPLETED
  ─submit_review─► PENDING_REVIEW ─review_return (lý do)──► RETURNED ─resume_investigation─► UNDER_INVESTIGATION
  ─review_pass (Rà soát, lý do)─► PENDING_APPROVAL ─reject / return_for_investigation (lý do)─► RETURNED
  ─approve (Lãnh đạo, lý do)─► APPROVED ─┬─ kết luận STR:    start_str_draft ─► STR_DRAFTING ─mark_reported─► REPORTED ─archive─► CLOSED
                                         └─ kết luận NO_STR: close_approved (lý do) ─► CLOSED
```

| Bước của đặc tả | Trạng thái / hành động |
|---|---|
| Case Intake | `create_case` → NEW |
| Initial Assessment | `start_assessment` → INITIAL_ASSESSMENT (có thể `close_no_action`) |
| Assignment | `assign` → ASSIGNED; `reassign` bất kỳ lúc nào hồ sơ còn mở |
| Investigation | `start_investigation` → UNDER_INVESTIGATION ↔ PENDING_INFO |
| Investigator Conclusion | `complete_investigation` (kết luận + kết quả) → `submit_review` |
| Reviewer Assessment | `review_pass` / `review_return` |
| Approval | `approve` / `reject` / `return_for_investigation` |
| Reporting Decision | `start_str_draft` → `mark_reported` (mô phỏng) → `archive`; hoặc `close_approved` |

Cán bộ điều tra **xem được** điểm rủi ro AI, bằng chứng, mạng lưới, SHAP (tab hồ sơ và Investigation Workspace); **ghi** nhận định, kết luận, đề xuất; **trình** cấp có thẩm quyền. Người phê duyệt **Approve / Reject / Return**, luôn kèm lý do.

## 3. Quy tắc chuyển trạng thái

Một hành động chỉ hợp lệ khi đủ **tất cả** điều kiện, kiểm theo thứ tự trong `CaseService._check`:
1. Hành động tồn tại trong cấu hình.
2. `human_only` và người thực hiện có vai trò `system` → **cấm** (AI không quyết định).
3. Vai trò nằm trong `roles` của bước chuyển.
4. Trạng thái hiện tại nằm trong `from`.
5. `assignee_only` → người thực hiện là cán bộ đang được phân công.
6. `when_conclusion` → kết luận phù hợp (STR mới được lập STR; NO_STR mới được đóng sau phê duyệt).
7. Nhiều mắt: người đã kết luận điều tra không được rà soát; người đã điều tra hoặc rà soát không được phê duyệt. Quy tắc dựa trên **lịch sử quyết định**, nên vẫn đúng khi người đó được đổi vai trò.
8. Trường bắt buộc (`requires`): lý do, người được giao (phải là cán bộ điều tra đang hoạt động), kết luận, kết quả điều tra.

Không có đường "nhảy cóc": ví dụ phê duyệt khi đang Chờ rà soát bị từ chối ở bước 4 (có test).

## 4. Nhánh đặc biệt

| Nhánh | Phương thức | Quyền | Hệ quả |
|---|---|---|---|
| Trả hồ sơ điều tra bổ sung | `review_return`, `reject`, `return_for_investigation` → RETURNED → `resume_investigation` | Rà soát / Lãnh đạo | Lý do bắt buộc; quay lại điều tra, giữ lịch sử quyết định |
| Chuyển cán bộ phụ trách | `reassign(case, assignee, reason)` | Lãnh đạo | Đóng phân công cũ (`ended_at`), tạo phân công mới; trạng thái giữ nguyên; cán bộ cũ mất quyền thao tác |
| Gộp hồ sơ trùng | `merge(source, target, reason)` | Lãnh đạo | Chuyển tài khoản, giao dịch, cảnh báo sang target; source → CLOSED, `merged_into = target` |
| Tách hồ sơ | `split(case, title, reason, accounts, tx_keys, alert_ids)` | Rà soát / Lãnh đạo | Hồ sơ con NEW, `parent_case_id`; các mục được chọn chuyển sang hồ sơ con |
| Đóng theo kết quả | `close_no_action` (đánh giá ban đầu), `close_approved` (NO_STR đã duyệt), `archive` (sau báo cáo), `merge` | theo bảng | Luôn ghi lý do / lịch sử |

## 5. Quyền xem

| Vai trò | Thấy hồ sơ |
|---|---|
| Cán bộ điều tra | Được phân công cho mình hoặc do mình tạo |
| Cán bộ rà soát, Lãnh đạo, Quản trị | Tất cả |
| Cán bộ Chi nhánh | Hồ sơ do mình chuyển lên |
| Hệ thống | Hồ sơ do hệ thống tạo |
