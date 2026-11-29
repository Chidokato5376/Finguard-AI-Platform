"""Lược đồ SQLite cho quản lý hồ sơ PCRT. Khóa chính, khóa ngoại, ràng buộc kiểm tra và trigger
chỉ-ghi-thêm cho audit_log và case_status_history (không người dùng nào sửa/xóa được qua SQL thường)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('branch_officer','investigator','reviewer','approver','admin','system')),
    active      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS cases (
    case_id       TEXT PRIMARY KEY,
    source_type   TEXT NOT NULL CHECK (source_type IN ('BRANCH_REFERRAL','EXTERNAL_REQUEST','INTERNAL_DETECTION','MANUAL_REFERRAL')),
    source_ref    TEXT,                       -- số văn bản, mã cảnh báo, đơn vị chuyển…
    source_detail TEXT,                       -- JSON: chi tiết tiếp nhận
    received_at   TEXT NOT NULL,
    due_date      TEXT,
    priority      TEXT NOT NULL,
    title         TEXT NOT NULL,
    description   TEXT,
    status        TEXT NOT NULL,
    assignee_id   TEXT REFERENCES users(user_id),
    created_by    TEXT NOT NULL REFERENCES users(user_id),
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    conclusion    TEXT CHECK (conclusion IN ('STR','NO_STR') OR conclusion IS NULL),
    findings      TEXT,
    merged_into   TEXT REFERENCES cases(case_id),
    parent_case_id TEXT REFERENCES cases(case_id),
    subgraph_ids  TEXT,                       -- JSON: mã mạng con Phase 4 gắn với hồ sơ
    is_demo       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id        TEXT PRIMARY KEY,
    tx_key          TEXT NOT NULL UNIQUE,
    account_id      TEXT, counterparty_id TEXT, tx_time TEXT, amount REAL, currency TEXT,
    score           REAL, level TEXT, model TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_alerts (
    case_id   TEXT NOT NULL REFERENCES cases(case_id),
    alert_id  TEXT NOT NULL REFERENCES alerts(alert_id),
    linked_by TEXT NOT NULL REFERENCES users(user_id),
    linked_at TEXT NOT NULL,
    PRIMARY KEY (case_id, alert_id)
);

CREATE TABLE IF NOT EXISTS case_accounts (
    case_id    TEXT NOT NULL REFERENCES cases(case_id),
    account_id TEXT NOT NULL,
    role       TEXT,                          -- nguồn / trung gian / đích / đối tượng chính…
    PRIMARY KEY (case_id, account_id)
);

CREATE TABLE IF NOT EXISTS case_transactions (
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    tx_key  TEXT NOT NULL,                    -- gửi|nhận|YYYY-MM-DDTHH:MM|số tiền
    note    TEXT,
    PRIMARY KEY (case_id, tx_key)
);

CREATE TABLE IF NOT EXISTS case_assignments (
    assignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL REFERENCES cases(case_id),
    assignee_id TEXT NOT NULL REFERENCES users(user_id),
    assigned_by TEXT NOT NULL REFERENCES users(user_id),
    assigned_at TEXT NOT NULL,
    ended_at    TEXT,
    reason      TEXT
);

CREATE TABLE IF NOT EXISTS investigation_notes (
    note_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id   TEXT NOT NULL REFERENCES cases(case_id),
    author_id TEXT NOT NULL REFERENCES users(user_id),
    kind      TEXT NOT NULL,
    text      TEXT,
    needs_verification INTEGER NOT NULL DEFAULT 0,
    verified_by TEXT REFERENCES users(user_id),
    verified_at TEXT,
    verification_result TEXT,
    outcome   TEXT,
    refs      TEXT,                           -- JSON: khóa giao dịch / mã mạng con
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS investigation_evidence (
    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id   TEXT NOT NULL REFERENCES cases(case_id),
    note_id   INTEGER REFERENCES investigation_notes(note_id),
    name      TEXT NOT NULL,
    size      INTEGER NOT NULL,
    sha256    TEXT NOT NULL,
    content   BLOB,
    added_by  TEXT NOT NULL REFERENCES users(user_id),
    added_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id    TEXT NOT NULL REFERENCES cases(case_id),
    stage      TEXT NOT NULL CHECK (stage IN ('investigator','reviewer')),
    decided_by TEXT NOT NULL REFERENCES users(user_id),
    decision   TEXT NOT NULL,
    rationale  TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_records (
    approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL REFERENCES cases(case_id),
    approver_id TEXT NOT NULL REFERENCES users(user_id),
    decision    TEXT NOT NULL CHECK (decision IN ('approve','reject','return','close_approved','mark_reported')),
    reason      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_status_history (
    history_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL REFERENCES cases(case_id),
    from_status TEXT,
    to_status   TEXT NOT NULL,
    action      TEXT NOT NULL,
    actor_id    TEXT NOT NULL REFERENCES users(user_id),
    reason      TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    case_id    TEXT,
    action     TEXT NOT NULL,
    field      TEXT,
    prev_value TEXT,
    new_value  TEXT,
    reason     TEXT
);

-- FA 2.0 Phase 7 — báo cáo STR: hồ sơ báo cáo, phiên bản (chỉ ghi thêm), rà soát / phê duyệt, nhật ký xuất file.
CREATE TABLE IF NOT EXISTS str_reports (
    report_id       TEXT PRIMARY KEY,
    case_id         TEXT NOT NULL REFERENCES cases(case_id),
    status          TEXT NOT NULL,
    current_version INTEGER NOT NULL,
    created_by      TEXT NOT NULL REFERENCES users(user_id),
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    submitted_ref   TEXT                       -- mã nộp MÔ PHỎNG, không phải mã của NHNN
);

CREATE TABLE IF NOT EXISTS str_report_versions (
    report_id   TEXT NOT NULL REFERENCES str_reports(report_id),
    version     INTEGER NOT NULL,
    content     TEXT NOT NULL,                 -- JSON: 11 nhóm thông tin + trường nhập tay
    sha256      TEXT NOT NULL,                 -- băm nội dung, in lên mọi file xuất
    edited_by   TEXT NOT NULL REFERENCES users(user_id),
    change_note TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (report_id, version)
);

CREATE TABLE IF NOT EXISTS str_report_reviews (
    review_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id   TEXT NOT NULL REFERENCES str_reports(report_id),
    version     INTEGER NOT NULL,
    stage       TEXT NOT NULL CHECK (stage IN ('investigator','reviewer','approver','submission')),
    decision    TEXT NOT NULL,
    user_id     TEXT NOT NULL REFERENCES users(user_id),
    reason      TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS str_exports (
    export_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id   TEXT NOT NULL REFERENCES str_reports(report_id),
    version     INTEGER NOT NULL,
    format      TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    size        INTEGER NOT NULL,
    user_id     TEXT NOT NULL REFERENCES users(user_id),
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_str_case ON str_reports(case_id);

CREATE TRIGGER IF NOT EXISTS str_versions_no_update BEFORE UPDATE ON str_report_versions
BEGIN SELECT RAISE(ABORT, 'str_report_versions chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS str_versions_no_delete BEFORE DELETE ON str_report_versions
BEGIN SELECT RAISE(ABORT, 'str_report_versions chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS str_reviews_no_update BEFORE UPDATE ON str_report_reviews
BEGIN SELECT RAISE(ABORT, 'str_report_reviews chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS str_reviews_no_delete BEFORE DELETE ON str_report_reviews
BEGIN SELECT RAISE(ABORT, 'str_report_reviews chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS str_exports_no_change BEFORE UPDATE ON str_exports
BEGIN SELECT RAISE(ABORT, 'str_exports chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS str_exports_no_delete BEFORE DELETE ON str_exports
BEGIN SELECT RAISE(ABORT, 'str_exports chỉ được ghi thêm'); END;

CREATE INDEX IF NOT EXISTS ix_cases_status ON cases(status);
CREATE INDEX IF NOT EXISTS ix_cases_assignee ON cases(assignee_id);
CREATE INDEX IF NOT EXISTS ix_audit_case ON audit_log(case_id);
CREATE INDEX IF NOT EXISTS ix_history_case ON case_status_history(case_id);

CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS history_no_update BEFORE UPDATE ON case_status_history
BEGIN SELECT RAISE(ABORT, 'case_status_history chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS history_no_delete BEFORE DELETE ON case_status_history
BEGIN SELECT RAISE(ABORT, 'case_status_history chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS approvals_no_change BEFORE UPDATE ON approval_records
BEGIN SELECT RAISE(ABORT, 'approval_records chỉ được ghi thêm'); END;
CREATE TRIGGER IF NOT EXISTS approvals_no_delete BEFORE DELETE ON approval_records
BEGIN SELECT RAISE(ABORT, 'approval_records chỉ được ghi thêm'); END;
"""

TABLES = ["users", "cases", "alerts", "case_alerts", "case_accounts", "case_transactions", "case_assignments",
          "investigation_notes", "investigation_evidence", "case_decisions", "approval_records",
          "case_status_history", "audit_log", "str_reports", "str_report_versions", "str_report_reviews",
          "str_exports"]


def connect(path: str | Path) -> sqlite3.Connection:
    path = str(path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn
