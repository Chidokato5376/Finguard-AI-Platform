"""FA 2.0 Phase 6 — AML Case Management & Human-in-the-loop.

db.py      — lược đồ SQLite (11 bảng nghiệp vụ + users + audit_log), trigger chỉ-ghi-thêm.
service.py — CaseService: mọi thay đổi đi qua đây; RBAC kiểm ở tầng xử lý, quy tắc chuyển trạng thái
             đọc từ config/fa2_case_workflow.yaml; ghi nhật ký kiểm toán có giá trị trước/sau.
"""

from src.cases.service import CaseService, PermissionDenied, WorkflowError  # noqa: F401
