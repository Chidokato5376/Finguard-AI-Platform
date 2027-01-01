"""CaseService — tầng xử lý duy nhất được phép thay đổi dữ liệu hồ sơ.

RBAC kiểm Ở ĐÂY (không chỉ ẩn nút trên giao diện): mọi phương thức thay đổi dữ liệu nhận `user_id`,
tra vai trò trong bảng users, đối chiếu cấu hình config/fa2_case_workflow.yaml và các quy tắc cứng:
  * vai trò `system` không được làm hành động `human_only` (AI không tự phê duyệt, không tự kết luận);
  * người kết luận ≠ người rà soát ≠ người phê duyệt trên cùng hồ sơ (nguyên tắc nhiều mắt);
  * một cảnh báo chỉ thuộc tối đa MỘT hồ sơ đang mở.
Mọi thay đổi ghi audit_log (giá trị trước / sau / lý do) và case_status_history.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import date, datetime
from pathlib import Path

import numpy as np

from src.cases.db import connect

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "fa2_case_workflow.yaml"
DEFAULT_USERS = [
    ("u_branch", "GDV Chi nhánh Hà Nội", "branch_officer"),
    ("u_inv1", "Cán bộ điều tra 01", "investigator"),
    ("u_inv2", "Cán bộ điều tra 02", "investigator"),
    ("u_rev", "Cán bộ rà soát", "reviewer"),
    ("u_mgr", "Trưởng phòng PCRT", "approver"),
    ("u_admin", "Quản trị hệ thống", "admin"),
    ("system", "Hệ thống FinGuard", "system"),
]


class PermissionDenied(Exception):
    """Vai trò không có quyền thực hiện hành động."""


class WorkflowError(Exception):
    """Hành động hợp quyền nhưng sai quy trình (trạng thái, thiếu thông tin, vi phạm quy tắc)."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _business_due(start: date, days: int) -> str:
    return str(np.busday_offset(np.datetime64(start, "D"), days, roll="forward"))


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path or os.environ.get("FINGUARD_CASE_WORKFLOW") or DEFAULT_CONFIG)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class CaseService:
    def __init__(self, db_path: str | Path = ":memory:", config: dict | None = None, bootstrap_users: bool = True):
        self.db_path = str(db_path)
        self.cfg = config or load_config()
        self.transitions = {t["action"]: t for t in self.cfg["transitions"]}
        self.terminal = {s for s, (_, end) in self.cfg["statuses"].items() if end}
        # hành động hồ sơ chỉ hợp lệ khi báo cáo STR ở trạng thái tương ứng (Phase 7); {} để tắt (thử nghiệm riêng Phase 6)
        self.report_gates = {"mark_reported": ["SUBMITTED_SIM"], "archive": ["ARCHIVED"]}
        self.lock = threading.RLock()
        self.conn = connect(self.db_path)
        if bootstrap_users and not self.conn.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            with self.lock, self.conn:
                for uid, name, role in DEFAULT_USERS:
                    self.conn.execute("INSERT INTO users VALUES (?,?,?,1)", (uid, name, role))
                    self._audit("bootstrap", None, "create_user", "role", None, role, f"{uid} · {name}")

    # ------------------------------------------------------------------ tiện ích
    def _q(self, sql: str, args=()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def _one(self, sql: str, args=()) -> dict | None:
        r = self.conn.execute(sql, args).fetchone()
        return dict(r) if r else None

    def _audit(self, user, case_id, action, field=None, prev=None, new=None, reason=None) -> None:
        self.conn.execute(
            "INSERT INTO audit_log (ts,user_id,case_id,action,field,prev_value,new_value,reason) VALUES (?,?,?,?,?,?,?,?)",
            (_now(), user, case_id, action, field, None if prev is None else str(prev),
             None if new is None else str(new), reason))

    def _history(self, case_id, from_s, to_s, action, user, reason=None) -> None:
        self.conn.execute(
            "INSERT INTO case_status_history (case_id,from_status,to_status,action,actor_id,reason,created_at) "
            "VALUES (?,?,?,?,?,?,?)", (case_id, from_s, to_s, action, user, reason, _now()))

    def _set(self, user, case_id, action, reason=None, **fields) -> None:
        """Cập nhật trường của hồ sơ, ghi audit từng trường có thay đổi (giá trị trước / sau)."""
        before = self._one("SELECT * FROM cases WHERE case_id=?", (case_id,))
        changed = {k: v for k, v in fields.items() if before.get(k) != v}
        if not changed:
            return
        sets = ", ".join(f"{k}=?" for k in changed) + ", updated_at=?"
        self.conn.execute(f"UPDATE cases SET {sets} WHERE case_id=?", (*changed.values(), _now(), case_id))
        for k, v in changed.items():
            self._audit(user, case_id, action, k, before.get(k), v, reason)

    def user(self, user_id: str) -> dict:
        u = self._one("SELECT * FROM users WHERE user_id=?", (user_id,))
        if not u or not u["active"]:
            raise PermissionDenied(f"Người dùng {user_id} không tồn tại hoặc đã khóa.")
        return u

    def role(self, user_id: str) -> str:
        return self.user(user_id)["role"]

    def users(self) -> list[dict]:
        return self._q("SELECT * FROM users ORDER BY role, user_id")

    def can(self, user_id: str, permission: str) -> bool:
        return self.role(user_id) in self.cfg["permissions"].get(permission, [])

    def _require(self, user_id: str, permission: str) -> str:
        role = self.role(user_id)
        if role not in self.cfg["permissions"].get(permission, []):
            raise PermissionDenied(f"Vai trò {self.cfg['roles'][role]} không có quyền «{permission}».")
        return role

    def _case(self, case_id: str) -> dict:
        c = self._one("SELECT * FROM cases WHERE case_id=?", (case_id,))
        if not c:
            raise WorkflowError(f"Không có hồ sơ {case_id}.")
        return c

    def _open(self, case: dict) -> None:
        if case["status"] in self.terminal:
            raise WorkflowError(f"Hồ sơ {case['case_id']} đã đóng.")

    # ------------------------------------------------------------------ người dùng
    def add_user(self, actor: str, user_id: str, name: str, role: str) -> None:
        self._require(actor, "manage_users")
        if role not in self.cfg["roles"]:
            raise WorkflowError(f"Vai trò không hợp lệ: {role}")
        with self.lock, self.conn:
            self.conn.execute("INSERT INTO users VALUES (?,?,?,1)", (user_id, name, role))
            self._audit(actor, None, "create_user", "role", None, role, f"{user_id} · {name}")

    def set_user(self, actor: str, user_id: str, role: str | None = None, active: bool | None = None) -> None:
        self._require(actor, "manage_users")
        if actor == user_id:
            raise WorkflowError("Không tự đổi vai trò / khóa tài khoản của chính mình.")
        before = self.user(user_id) if active is None else self._one("SELECT * FROM users WHERE user_id=?", (user_id,))
        with self.lock, self.conn:
            if role is not None and role != before["role"]:
                if role not in self.cfg["roles"]:
                    raise WorkflowError(f"Vai trò không hợp lệ: {role}")
                self.conn.execute("UPDATE users SET role=? WHERE user_id=?", (role, user_id))
                self._audit(actor, None, "change_role", f"users.{user_id}.role", before["role"], role)
            if active is not None and int(active) != before["active"]:
                self.conn.execute("UPDATE users SET active=? WHERE user_id=?", (int(active), user_id))
                self._audit(actor, None, "set_active", f"users.{user_id}.active", before["active"], int(active))

    # ------------------------------------------------------------------ cảnh báo
    def register_alert(self, user: str, tx_key: str, *, account_id=None, counterparty_id=None, tx_time=None,
                       amount=None, currency=None, score=None, level=None, model=None) -> str:
        """Lưu một cảnh báo (idempotent theo khóa giao dịch). Trả về alert_id."""
        self._require(user, "register_alert")
        found = self._one("SELECT alert_id FROM alerts WHERE tx_key=?", (tx_key,))
        if found:
            return found["alert_id"]
        with self.lock, self.conn:
            n = self.conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] + 1
            alert_id = f"ALR-{n:06d}"
            self.conn.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                              (alert_id, tx_key, account_id, counterparty_id, None if tx_time is None else str(tx_time),
                               amount, currency, score, level, model, _now()))
            self._audit(user, None, "register_alert", "alert_id", None, alert_id, tx_key)
        return alert_id

    def alert_by_key(self, tx_key: str) -> dict | None:
        return self._one("SELECT * FROM alerts WHERE tx_key=?", (tx_key,))

    def open_case_of_alert(self, alert_id: str) -> str | None:
        r = self._one("SELECT c.case_id FROM case_alerts ca JOIN cases c USING(case_id) "
                      f"WHERE ca.alert_id=? AND c.status NOT IN ({','.join('?' * len(self.terminal))})",
                      (alert_id, *self.terminal))
        return r["case_id"] if r else None

    def open_case_of_subject(self, subject: str, tx_key: str | None = None) -> str | None:
        """Hồ sơ đang mở đã tạo từ chủ thể này trong Investigation Workspace (hoặc đang giữ cảnh báo của tx_key)."""
        alert = self.alert_by_key(tx_key) if tx_key else None
        if alert and (found := self.open_case_of_alert(alert["alert_id"])):
            return found
        rows = self._q(f"SELECT case_id, source_detail FROM cases WHERE status NOT IN ({','.join('?' * len(self.terminal))}) "
                       "ORDER BY created_at, case_id", tuple(self.terminal))
        return next((r["case_id"] for r in rows if json.loads(r["source_detail"] or "{}").get("Chủ thể") == subject), None)

    def _link_alert(self, user, case_id, alert_id) -> None:
        other = self.open_case_of_alert(alert_id)
        if other and other != case_id:
            raise WorkflowError(f"Cảnh báo {alert_id} đã thuộc hồ sơ đang mở {other} — dùng gộp hồ sơ thay vì tạo trùng.")
        self.conn.execute("INSERT OR IGNORE INTO case_alerts VALUES (?,?,?,?)", (case_id, alert_id, user, _now()))
        self._audit(user, case_id, "link_alert", "alert_id", None, alert_id)

    def link_alert(self, user: str, case_id: str, alert_id: str) -> None:
        self._require(user, "link_alert")
        with self.lock, self.conn:
            self._open(self._case(case_id))
            self._link_alert(user, case_id, alert_id)

    # ------------------------------------------------------------------ tạo hồ sơ
    def create_case(self, user: str, source_type: str, title: str, *, description: str = "", priority: str = "Trung bình",
                    accounts=(), tx_keys=(), alert_ids=(), source_ref: str | None = None, source_detail: dict | None = None,
                    received_at: str | None = None, due_date: str | None = None, subgraph_ids=(),
                    is_demo: bool = False) -> str:
        role = self._require(user, "create_case")
        if source_type not in self.cfg["sources"]:
            raise WorkflowError(f"Nguồn tiếp nhận không hợp lệ: {source_type}")
        if role == "branch_officer" and source_type != "BRANCH_REFERRAL":
            raise PermissionDenied("Chi nhánh / PGD chỉ được tạo hồ sơ nguồn BRANCH_REFERRAL.")
        if role == "system" and source_type != "INTERNAL_DETECTION":
            raise PermissionDenied("Hệ thống chỉ được tạo hồ sơ nguồn INTERNAL_DETECTION.")
        if priority not in self.cfg["priorities"]:
            raise WorkflowError(f"Mức ưu tiên không hợp lệ: {priority}")
        if not title.strip():
            raise WorkflowError("Thiếu tiêu đề hồ sơ.")
        received = received_at or _now()
        sla = self.cfg["sources"][source_type]["sla_days"]
        due = due_date or (_business_due(date.fromisoformat(received[:10]), sla) if sla else None)
        with self.lock, self.conn:
            n = self.conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] + 1
            case_id = f"CASE-{n:05d}"
            self.conn.execute(
                "INSERT INTO cases (case_id,source_type,source_ref,source_detail,received_at,due_date,priority,title,"
                "description,status,assignee_id,created_by,created_at,updated_at,subgraph_ids,is_demo) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (case_id, source_type, source_ref, json.dumps(source_detail or {}, ensure_ascii=False), received, due,
                 priority, title.strip(), description, "NEW", None, user, _now(), _now(),
                 json.dumps(list(subgraph_ids)), int(is_demo)))
            self._history(case_id, None, "NEW", "create", user)
            self._audit(user, case_id, "create_case", "status", None, "NEW", f"{source_type} · {title.strip()}")
            for a in dict.fromkeys(accounts):
                self.conn.execute("INSERT OR IGNORE INTO case_accounts VALUES (?,?,?)", (case_id, a, None))
            for k in dict.fromkeys(tx_keys):
                self.conn.execute("INSERT OR IGNORE INTO case_transactions VALUES (?,?,?)", (case_id, k, None))
            for alert_id in dict.fromkeys(alert_ids):
                self._link_alert(user, case_id, alert_id)
        return case_id

    # ------------------------------------------------------------------ chuyển trạng thái
    def _investigators(self, case_id: str) -> set[str]:
        return {r["decided_by"] for r in self._q(
            "SELECT decided_by FROM case_decisions WHERE case_id=? AND stage='investigator'", (case_id,))}

    def _reviewers(self, case_id: str) -> set[str]:
        return {r["decided_by"] for r in self._q(
            "SELECT decided_by FROM case_decisions WHERE case_id=? AND stage='reviewer'", (case_id,))}

    def _check(self, user: str, case: dict, action: str) -> dict:
        """Mọi kiểm tra trước một hành động đổi trạng thái; raise nếu không được phép."""
        t = self.transitions.get(action)
        if t is None:
            raise WorkflowError(f"Không có hành động {action}.")
        role = self.role(user)
        if t.get("human_only") and role == "system":
            raise PermissionDenied("Hệ thống AI không được thực hiện hành động này — bắt buộc con người quyết định.")
        if role not in t["roles"]:
            raise PermissionDenied(f"Vai trò {self.cfg['roles'][role]} không được «{self.cfg['labels'][action]}».")
        if case["status"] not in t["from"]:
            raise WorkflowError(f"Không thể «{self.cfg['labels'][action]}» khi hồ sơ đang ở trạng thái "
                                f"«{self.cfg['statuses'][case['status']][0]}».")
        if t.get("assignee_only") and case["assignee_id"] != user:
            raise PermissionDenied("Chỉ cán bộ được phân công hồ sơ mới thực hiện được.")
        if t.get("when_conclusion") and case["conclusion"] != t["when_conclusion"]:
            raise WorkflowError(f"Chỉ áp dụng khi kết luận là {t['when_conclusion']}.")
        if action in ("review_pass", "review_return") and user in self._investigators(case["case_id"]):
            raise PermissionDenied("Người kết luận điều tra không được tự rà soát hồ sơ của mình.")
        if action in ("approve", "reject", "return_for_investigation", "close_approved", "mark_reported") and \
                user in self._investigators(case["case_id"]) | self._reviewers(case["case_id"]):
            raise PermissionDenied("Người điều tra / rà soát không được phê duyệt hồ sơ mình đã xử lý.")
        # Phase 7: chỉ ghi nhận "đã báo cáo" / lưu trữ khi báo cáo STR tương ứng đã đi hết vòng duyệt (src/reporting).
        if action in self.report_gates:
            need = self.report_gates[action]
            if not self._one(f"SELECT 1 x FROM str_reports WHERE case_id=? AND status IN ({','.join('?' * len(need))})",
                             (case["case_id"], *need)):
                raise WorkflowError("Thực hiện qua mô-đun Báo cáo STR: báo cáo của hồ sơ phải ở trạng thái "
                                    f"{' / '.join(need)} trước.")
        return t

    def available_actions(self, user: str, case_id: str) -> list[dict]:
        case = self._case(case_id)
        out = []
        for action, t in self.transitions.items():
            try:
                self._check(user, case, action)
            except (PermissionDenied, WorkflowError):
                continue
            out.append({"action": action, "label": self.cfg["labels"][action], "requires": t.get("requires", []),
                        "to": t["to"]})
        return out

    def act(self, user: str, case_id: str, action: str, *, reason: str | None = None, assignee: str | None = None,
            conclusion: str | None = None, findings: str | None = None) -> str:
        with self.lock, self.conn:
            return self._act(user, case_id, action, reason=reason, assignee=assignee, conclusion=conclusion,
                             findings=findings)

    def _act(self, user: str, case_id: str, action: str, *, reason: str | None = None, assignee: str | None = None,
             conclusion: str | None = None, findings: str | None = None) -> str:
        """Như act() nhưng chạy trong giao dịch CSDL của bên gọi (dùng khi một thao tác STR kéo theo đổi trạng thái hồ sơ)."""
        case = self._case(case_id)
        t = self._check(user, case, action)
        need = set(t.get("requires", []))
        if "reason" in need and not (reason or "").strip():
            raise WorkflowError("Cần ghi lý do / nhận xét.")
        if "findings" in need and not (findings or "").strip():
            raise WorkflowError("Cần ghi kết quả điều tra.")
        if "conclusion" in need and conclusion not in self.cfg["conclusions"]:
            raise WorkflowError(f"Kết luận phải là một trong {list(self.cfg['conclusions'])}.")
        if "assignee" in need:
            a = self.user(assignee) if assignee else None
            if not a or a["role"] != "investigator":
                raise WorkflowError("Phải phân công cho một cán bộ điều tra đang hoạt động.")
        fields = {"status": t["to"]}
        if action == "assign":
            self._assign(user, case_id, assignee, reason)
        if action == "complete_investigation":
            fields.update(conclusion=conclusion, findings=findings.strip())
            self.conn.execute("INSERT INTO case_decisions (case_id,stage,decided_by,decision,rationale,created_at) "
                              "VALUES (?,?,?,?,?,?)", (case_id, "investigator", user, conclusion, findings, _now()))
        if action in ("review_pass", "review_return"):
            self.conn.execute("INSERT INTO case_decisions (case_id,stage,decided_by,decision,rationale,created_at) "
                              "VALUES (?,?,?,?,?,?)", (case_id, "reviewer", user, action, reason, _now()))
        if action in ("approve", "reject", "return_for_investigation", "close_approved", "mark_reported"):
            decision = {"return_for_investigation": "return"}.get(action, action)
            self.conn.execute("INSERT INTO approval_records (case_id,approver_id,decision,reason,created_at) "
                              "VALUES (?,?,?,?,?)", (case_id, user, decision, reason, _now()))
        self._set(user, case_id, action, reason, **fields)
        self._history(case_id, case["status"], t["to"], action, user, reason)
        return t["to"]

    def _assign(self, actor, case_id, assignee, reason) -> None:
        self.conn.execute("UPDATE case_assignments SET ended_at=? WHERE case_id=? AND ended_at IS NULL", (_now(), case_id))
        self.conn.execute("INSERT INTO case_assignments (case_id,assignee_id,assigned_by,assigned_at,reason) "
                          "VALUES (?,?,?,?,?)", (case_id, assignee, actor, _now(), reason))
        self._set(actor, case_id, "assign", reason, assignee_id=assignee)

    def reassign(self, user: str, case_id: str, assignee: str, reason: str) -> None:
        self._require(user, "reassign")
        if not (reason or "").strip():
            raise WorkflowError("Cần ghi lý do chuyển cán bộ.")
        with self.lock, self.conn:
            case = self._case(case_id)
            self._open(case)
            if case["assignee_id"] is None:
                raise WorkflowError("Hồ sơ chưa được phân công — dùng «Phân công».")
            a = self.user(assignee)
            if a["role"] != "investigator" or assignee == case["assignee_id"]:
                raise WorkflowError("Phải chuyển cho một cán bộ điều tra khác.")
            self._assign(user, case_id, assignee, reason)

    # ------------------------------------------------------------------ gộp / tách
    def merge(self, user: str, source_id: str, target_id: str, reason: str) -> None:
        """Gộp hồ sơ trùng: chuyển tài khoản, giao dịch, cảnh báo sang target; đóng source (merged_into)."""
        self._require(user, "merge")
        if source_id == target_id:
            raise WorkflowError("Không gộp hồ sơ vào chính nó.")
        if not (reason or "").strip():
            raise WorkflowError("Cần ghi lý do gộp.")
        with self.lock, self.conn:
            src, dst = self._case(source_id), self._case(target_id)
            self._open(src)
            self._open(dst)
            for table, col in (("case_accounts", "account_id"), ("case_transactions", "tx_key")):
                self.conn.execute(f"INSERT OR IGNORE INTO {table} (case_id,{col}) SELECT ?, {col} FROM {table} "
                                  "WHERE case_id=?", (target_id, source_id))
            for r in self._q("SELECT alert_id FROM case_alerts WHERE case_id=?", (source_id,)):
                self.conn.execute("DELETE FROM case_alerts WHERE case_id=? AND alert_id=?", (source_id, r["alert_id"]))
                self.conn.execute("INSERT OR IGNORE INTO case_alerts VALUES (?,?,?,?)", (target_id, r["alert_id"], user, _now()))
                self._audit(user, target_id, "merge", "alert_id", source_id, r["alert_id"], reason)
            self._set(user, source_id, "merge", reason, status="CLOSED", merged_into=target_id)
            self._history(source_id, src["status"], "CLOSED", "merge", user, f"Gộp vào {target_id}: {reason}")
            self._audit(user, target_id, "merge", "merged_from", None, source_id, reason)

    def split(self, user: str, case_id: str, title: str, reason: str, accounts=(), tx_keys=(), alert_ids=()) -> str:
        """Tách một phần hồ sơ thành hồ sơ mới (parent_case_id), chuyển các mục được chọn sang hồ sơ con."""
        self._require(user, "split")
        if not (reason or "").strip():
            raise WorkflowError("Cần ghi lý do tách.")
        if not (accounts or tx_keys or alert_ids):
            raise WorkflowError("Chọn ít nhất một tài khoản / giao dịch / cảnh báo để tách.")
        with self.lock, self.conn:
            parent = self._case(case_id)
            self._open(parent)
            own = lambda table, col: {r[col] for r in self._q(f"SELECT {col} FROM {table} WHERE case_id=?", (case_id,))}  # noqa: E731
            for items, table, col in ((accounts, "case_accounts", "account_id"), (tx_keys, "case_transactions", "tx_key"),
                                      (alert_ids, "case_alerts", "alert_id")):
                missing = set(items) - own(table, col)
                if missing:
                    raise WorkflowError(f"Không thuộc hồ sơ {case_id}: {sorted(missing)[:3]}")
            n = self.conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] + 1
            child = f"CASE-{n:05d}"
            self.conn.execute(
                "INSERT INTO cases (case_id,source_type,source_ref,source_detail,received_at,due_date,priority,title,"
                "description,status,assignee_id,created_by,created_at,updated_at,parent_case_id,subgraph_ids,is_demo) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (child, parent["source_type"], parent["source_ref"], parent["source_detail"], parent["received_at"],
                 parent["due_date"], parent["priority"], title, f"Tách từ {case_id}: {reason}", "NEW", None, user,
                 _now(), _now(), case_id, "[]", parent["is_demo"]))
            self._history(child, None, "NEW", "split", user, f"Tách từ {case_id}: {reason}")
            for items, table, col in ((accounts, "case_accounts", "account_id"), (tx_keys, "case_transactions", "tx_key"),
                                      (alert_ids, "case_alerts", "alert_id")):
                for it in items:
                    self.conn.execute(f"DELETE FROM {table} WHERE case_id=? AND {col}=?", (case_id, it))
                    if table == "case_alerts":
                        self.conn.execute("INSERT INTO case_alerts VALUES (?,?,?,?)", (child, it, user, _now()))
                    else:
                        self.conn.execute(f"INSERT OR IGNORE INTO {table} (case_id,{col}) VALUES (?,?)", (child, it))
                    self._audit(user, case_id, "split", col, it, child, reason)
            self._audit(user, child, "create_case", "parent_case_id", None, case_id, reason)
        return child

    # ------------------------------------------------------------------ ghi chú & bằng chứng
    def _can_work(self, user: str, case: dict, permission: str) -> None:
        role = self._require(user, permission)
        self._open(case)
        if role == "investigator" and case["assignee_id"] != user:
            raise PermissionDenied("Cán bộ điều tra chỉ làm việc trên hồ sơ được phân công.")

    def add_note(self, user: str, case_id: str, text: str, kind: str = "Ghi chú", needs_verification: bool = False,
                 outcome: str | None = None, refs=()) -> int:
        with self.lock, self.conn:
            case = self._case(case_id)
            self._can_work(user, case, "add_note")
            if not (text or "").strip() and not outcome:
                raise WorkflowError("Ghi chú trống.")
            cur = self.conn.execute(
                "INSERT INTO investigation_notes (case_id,author_id,kind,text,needs_verification,outcome,refs,created_at) "
                "VALUES (?,?,?,?,?,?,?,?)", (case_id, user, kind, (text or "").strip(),
                                             int(needs_verification or kind == "Cần xác minh"), outcome,
                                             json.dumps(list(refs), ensure_ascii=False), _now()))
            self._audit(user, case_id, "add_note", "note_id", None, cur.lastrowid, f"[{kind}] {(text or '')[:200]}")
        return cur.lastrowid

    def add_evidence(self, user: str, case_id: str, name: str, data: bytes, note_id: int | None = None) -> dict:
        with self.lock, self.conn:
            case = self._case(case_id)
            self._can_work(user, case, "add_evidence")
            sha = hashlib.sha256(data).hexdigest()
            cur = self.conn.execute(
                "INSERT INTO investigation_evidence (case_id,note_id,name,size,sha256,content,added_by,added_at) "
                "VALUES (?,?,?,?,?,?,?,?)", (case_id, note_id, name, len(data), sha, data, user, _now()))
            self._audit(user, case_id, "add_evidence", "sha256", None, sha, f"{name} ({len(data)} B)")
        return {"evidence_id": cur.lastrowid, "sha256": sha, "size": len(data)}

    def verify_note(self, user: str, case_id: str, note_id: int, result: str) -> None:
        with self.lock, self.conn:
            case = self._case(case_id)
            self._can_work(user, case, "verify_note")
            n = self._one("SELECT * FROM investigation_notes WHERE note_id=? AND case_id=?", (note_id, case_id))
            if not n or not n["needs_verification"] or n["verified_by"]:
                raise WorkflowError("Mục này không chờ xác minh.")
            if not (result or "").strip():
                raise WorkflowError("Cần ghi kết quả xác minh.")
            self.conn.execute("UPDATE investigation_notes SET verified_by=?, verified_at=?, verification_result=? "
                              "WHERE note_id=?", (user, _now(), result.strip(), note_id))
            self._audit(user, case_id, "verify_note", f"note {note_id}", "chờ xác minh", "đã xác minh", result.strip())

    # ------------------------------------------------------------------ truy vấn
    def can_view(self, user: str, case: dict) -> bool:
        role = self.role(user)
        if role in self.cfg["permissions"]["view_all_cases"]:
            return True
        if role == "investigator":
            return case["assignee_id"] == user or case["created_by"] == user
        return case["created_by"] == user

    def get_case(self, case_id: str, user: str | None = None) -> dict:
        c = self._case(case_id)
        if user is not None and not self.can_view(user, c):
            raise PermissionDenied("Không có quyền xem hồ sơ này.")
        c["source_detail"] = json.loads(c["source_detail"] or "{}")
        c["subgraph_ids"] = json.loads(c["subgraph_ids"] or "[]")
        c["accounts"] = [r["account_id"] for r in self._q("SELECT account_id FROM case_accounts WHERE case_id=? ORDER BY rowid", (case_id,))]
        c["tx_keys"] = [r["tx_key"] for r in self._q("SELECT tx_key FROM case_transactions WHERE case_id=? ORDER BY rowid", (case_id,))]
        c["alerts"] = self._q("SELECT a.* FROM case_alerts ca JOIN alerts a USING(alert_id) WHERE ca.case_id=?", (case_id,))
        c["notes"] = self._q("SELECT * FROM investigation_notes WHERE case_id=? ORDER BY note_id", (case_id,))
        for n in c["notes"]:
            n["refs"] = json.loads(n["refs"] or "[]")
        c["evidence"] = self._q("SELECT evidence_id,note_id,name,size,sha256,added_by,added_at FROM investigation_evidence "
                                "WHERE case_id=? ORDER BY evidence_id", (case_id,))
        c["decisions"] = self._q("SELECT * FROM case_decisions WHERE case_id=? ORDER BY decision_id", (case_id,))
        c["approvals"] = self._q("SELECT * FROM approval_records WHERE case_id=? ORDER BY approval_id", (case_id,))
        c["assignments"] = self._q("SELECT * FROM case_assignments WHERE case_id=? ORDER BY assignment_id", (case_id,))
        c["history"] = self._q("SELECT * FROM case_status_history WHERE case_id=? ORDER BY history_id", (case_id,))
        c["status_label"] = self.cfg["statuses"][c["status"]][0]
        return c

    def evidence_content(self, user: str, case_id: str, evidence_id: int) -> bytes:
        if not self.can_view(user, self._case(case_id)):
            raise PermissionDenied("Không có quyền xem hồ sơ này.")
        return self._one("SELECT content FROM investigation_evidence WHERE evidence_id=? AND case_id=?",
                         (evidence_id, case_id))["content"]

    def list_cases(self, user: str, include_closed: bool = False) -> list[dict]:
        rows = self._q("SELECT * FROM cases ORDER BY created_at DESC, case_id DESC")
        out = [r for r in rows if self.can_view(user, r) and (include_closed or r["status"] not in self.terminal)]
        for r in out:
            r["status_label"] = self.cfg["statuses"][r["status"]][0]
        return out

    def audit(self, user: str, case_id: str | None = None, limit: int = 500) -> list[dict]:
        if case_id is not None and self.can_view(user, self._case(case_id)):
            return self._q("SELECT * FROM audit_log WHERE case_id=? ORDER BY audit_id DESC LIMIT ?", (case_id, limit))
        self._require(user, "view_audit")
        if case_id is None:
            return self._q("SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?", (limit,))
        return self._q("SELECT * FROM audit_log WHERE case_id=? ORDER BY audit_id DESC LIMIT ?", (case_id, limit))

    def counts_by_status(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self._q("SELECT status, COUNT(*) n FROM cases GROUP BY status")}

    def is_empty(self) -> bool:
        return self._one("SELECT 1 x FROM cases LIMIT 1") is None
