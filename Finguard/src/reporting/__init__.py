"""FA 2.0 Phase 7 — STR Reporting.

builder.py — dựng nội dung bản nháp STR (11 nhóm) từ hồ sơ + bằng chứng, đánh dấu trường thiếu, không suy diễn.
service.py — STRService: phiên bản (chỉ ghi thêm), vòng duyệt cán bộ lập → rà soát → phê duyệt, kiểm tra báo cáo,
             nộp MÔ PHỎNG (không có kết nối tới NHNN).
export.py  — DOCX, PDF, sơ đồ mạng lưới PNG, gói ZIP có manifest SHA-256.
"""

from src.reporting.service import STRService  # noqa: F401
