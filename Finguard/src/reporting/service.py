"""STRService — bản nháp, vòng duyệt, phiên bản và kiểm tra báo cáo STR (FA 2.0 Phase 7).

Dùng chung CSDL, khóa và nhật ký kiểm toán với CaseService. Quy tắc cứng:
  * KHÔNG có mã gửi báo cáo ra ngoài: `submit_simulated` chỉ đổi trạng thái và sinh mã nộp MÔ PHỎNG;
  * vai trò `system` không làm được bước nào; người lập ≠ người rà soát ≠ người phê duyệt;
  * chỉ sửa khi bản nháp ở DRAFT, mỗi lần sửa là một phiên bản mới (bảng phiên bản chỉ ghi thêm, có băm SHA-256);
  * các bước gate chỉ đi tiếp khi kiểm tra báo cáo không còn lỗi.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from src.cases.service import CaseService, PermissionDenied, WorkflowError, _now
from src.reporting.builder import build_content

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "fa2_str_reporting.yaml"
CASE_STATUS_FOR = {  # trạng thái hồ sơ hợp lệ ứng với từng trạng thái báo cáo
    "DRAFT": {"STR_DRAFTING"}, "UNDER_REVIEW": {"STR_DRAFTING"}, "PENDING_APPROVAL": {"STR_DRAFTING"},
    "APPROVED": {"STR_DRAFTING"}, "READY_FOR_SUBMISSION": {"STR_DRAFTING"}, "SUBMITTED_SIM": {"REPORTED"},
    "ARCHIVED": {"CLOSED"},
}


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path or os.environ.get("FINGUARD_STR_CONFIG") or DEFAULT_CONFIG)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def content_hash(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class STRService:
    def __init__(self, cases: CaseService, config: dict | None = None):
        self.cs = cases
        self.cfg = config or load_config()
        self.transitions = {t["action"]: t for t in self.cfg["transitions"]}

    # ------------------------------------------------------------------ truy vấn
    def _report(self, report_id: str) -> dict:
        r = self.cs._one("SELECT * FROM str_reports WHERE report_id=?", (report_id,))
        if not r:
            raise WorkflowError(f"Không có báo cáo {report_id}.")
        return r

    def _version(self, report_id: str, version: int) -> dict:
        v = self.cs._one("SELECT * FROM str_report_versions WHERE report_id=? AND version=?", (report_id, version))
        v["content"] = json.loads(v["content"])
        return v

    def report_of_case(self, case_id: str) -> dict | None:
        r = self.cs._one("SELECT report_id FROM str_reports WHERE case_id=? ORDER BY created_at DESC, report_id DESC LIMIT 1",
                         (case_id,))
        return self.get(r["report_id"]) if r else None

    def get(self, report_id: str, user: str | None = None) -> dict:
        r = self._report(report_id)
        if user is not None and not self.cs.can_view(user, self.cs._case(r["case_id"])):
            raise PermissionDenied("Không có quyền xem báo cáo này.")
        cur = self._version(report_id, r["current_version"])
        r["content"], r["sha256"] = cur["content"], cur["sha256"]
        r["status_label"] = self.cfg["statuses"][r["status"]]
        r["versions"] = self.cs._q("SELECT report_id,version,sha256,edited_by,change_note,created_at FROM str_report_versions "
                                   "WHERE report_id=? ORDER BY version", (report_id,))
        r["reviews"] = self.cs._q("SELECT * FROM str_report_reviews WHERE report_id=? ORDER BY review_id", (report_id,))
        for x in r["reviews"]:
            x["decision_label"] = self.cfg["labels"].get(x["decision"], x["decision"])
        r["exports"] = self.cs._q("SELECT * FROM str_exports WHERE report_id=? ORDER BY export_id", (report_id,))
        return r

    def version_content(self, report_id: str, version: int) -> dict:
        return self._version(report_id, version)["content"]

    def list_reports(self, user: str) -> list[dict]:
        rows = self.cs._q("SELECT r.*, c.title, c.assignee_id, c.created_by FROM str_reports r JOIN cases c USING(case_id) "
                          "ORDER BY r.updated_at DESC")
        out = [r for r in rows if self.cs.can_view(user, r)]
        for r in out:
            r["status_label"] = self.cfg["statuses"][r["status"]]
        return out

    def _users(self) -> dict:
        return {u["user_id"]: u["name"] for u in self.cs.users()}

    # ------------------------------------------------------------------ tạo & sửa
    def _check_editor(self, user: str, case: dict) -> None:
        role = self.cs.role(user)
        if role == "system":
            raise PermissionDenied("Hệ thống AI không lập / sửa báo cáo STR — bắt buộc cán bộ thực hiện.")
        if role not in self.cfg["edit_roles"] or case["assignee_id"] != user:
            raise PermissionDenied("Chỉ cán bộ điều tra được phân công hồ sơ mới lập / sửa bản nháp STR.")

    def _write_version(self, user, report_id, version, content, note) -> str:
        sha = content_hash(content)
        self.cs.conn.execute("INSERT INTO str_report_versions VALUES (?,?,?,?,?,?,?)",
                             (report_id, version, json.dumps(content, ensure_ascii=False, default=str), sha, user, note, _now()))
        return sha

    def create_report(self, user: str, case_id: str, evidence: dict, manual: dict | None = None) -> str:
        with self.cs.lock, self.cs.conn:
            case = self.cs.get_case(case_id)
            self._check_editor(user, case)
            if case["status"] != "STR_DRAFTING" or case["conclusion"] != "STR":
                raise WorkflowError("Chỉ lập bản nháp STR khi hồ sơ đã được phê duyệt với kết luận STR và đang ở «Đang lập STR».")
            active = self.cs._one("SELECT report_id FROM str_reports WHERE case_id=? AND status!='ARCHIVED'", (case_id,))
            if active:
                raise WorkflowError(f"Hồ sơ đã có báo cáo {active['report_id']} — sửa báo cáo đó thay vì tạo mới.")
            n = self.cs.conn.execute("SELECT COUNT(*) FROM str_reports WHERE case_id=?", (case_id,)).fetchone()[0] + 1
            report_id = f"STR-{case_id.removeprefix('CASE-')}-{n:02d}"
            content = build_content(case, evidence, self.cfg, self.cs.cfg, self._users(), manual,
                                    meta={"report_id": report_id, "version": 1})
            self.cs.conn.execute("INSERT INTO str_reports VALUES (?,?,?,?,?,?,?,?)",
                                 (report_id, case_id, "DRAFT", 1, user, _now(), _now(), None))
            sha = self._write_version(user, report_id, 1, content, "Bản nháp tự động từ hồ sơ")
            self.cs._audit(user, case_id, "str_create", "str_status", None, "DRAFT", f"{report_id} v1 · {sha[:12]}")
        return report_id

    def _new_version(self, user, report_id, build, note) -> int:
        r = self._report(report_id)
        case = self.cs.get_case(r["case_id"])
        self._check_editor(user, case)
        if r["status"] != "DRAFT":
            raise WorkflowError("Chỉ sửa được khi báo cáo ở trạng thái Bản nháp (trả về để sửa nếu đang duyệt).")
        prev = self._version(report_id, r["current_version"])
        ver = r["current_version"] + 1
        content = build(case, prev["content"])
        content["meta"].update(report_id=report_id, version=ver)
        if content_hash({**content, "meta": {}}) == content_hash({**prev["content"], "meta": {}}):
            raise WorkflowError("Nội dung không thay đổi — không tạo phiên bản mới.")
        sha = self._write_version(user, report_id, ver, content, note)
        self.cs.conn.execute("UPDATE str_reports SET current_version=?, updated_at=? WHERE report_id=?", (ver, _now(), report_id))
        self.cs._audit(user, r["case_id"], "str_edit", "str_version", r["current_version"], ver, f"{note or ''} · {sha[:12]}")
        return ver

    def edit(self, user: str, report_id: str, manual: dict, change_note: str = "", evidence: dict | None = None) -> int:
        """Lưu trường nhập tay (và tùy chọn: dựng lại phần tự động từ `evidence`) thành phiên bản mới."""
        def build(case, prev):
            merged = {**prev["manual"], **{k: v for k, v in manual.items() if k in prev["manual"]}}
            if evidence is None:
                out = json.loads(json.dumps(prev))
                out["manual"] = merged
                return _rebuild_manual(out, merged, self.cfg)
            return build_content(case, evidence, self.cfg, self.cs.cfg, self._users(), merged)
        with self.cs.lock, self.cs.conn:
            return self._new_version(user, report_id, build, change_note or "Chỉnh sửa trường nhập tay")

    def refresh(self, user: str, report_id: str, evidence: dict, change_note: str = "") -> int:
        """Dựng lại phần tự động từ hồ sơ hiện tại (giữ trường nhập tay)."""
        def build(case, prev):
            return build_content(case, evidence, self.cfg, self.cs.cfg, self._users(), prev["manual"])
        with self.cs.lock, self.cs.conn:
            return self._new_version(user, report_id, build, change_note or "Cập nhật dữ liệu từ hồ sơ")

    # ------------------------------------------------------------------ kiểm tra báo cáo (Task 6)
    def audit_check(self, report_id: str) -> list[dict]:
        r = self._report(report_id)
        cur = self._version(report_id, r["current_version"])
        c = cur["content"]
        case = self.cs.get_case(r["case_id"])
        a = self.cfg["audit"]
        out = []

        def add(check, ok, msg, severity="error"):
            out.append({"check": check, "ok": bool(ok), "severity": severity, "message": msg})

        miss = c["completeness"]["missing"]
        add("missing_info", not miss, "Đủ trường bắt buộc" if not miss else
            "Thiếu: " + "; ".join(f"{m['label']} ({self.cfg['sections'][m['section']].split('. ', 1)[-1]})" for m in miss))
        mf = {m["key"]: m for m in self.cfg["manual_fields"]}
        short = [mf[k]["label"] for k, v in c["manual"].items()
                 if v and mf.get(k, {}).get("min_length") and len(v) < mf[k]["min_length"]]
        add("missing_info_length", not short, "Độ dài mô tả đạt yêu cầu" if not short else
            "Quá ngắn (cần mô tả cụ thể hơn): " + "; ".join(short))

        rows = c["sections"]["related_transactions"]["rows"]
        add("missing_evidence_transactions", len(rows) >= a["min_transactions"],
            f"{len(rows)} giao dịch làm căn cứ" if rows else "Không có giao dịch nào làm căn cứ")
        att = c["sections"]["supporting_evidence"]["items"]
        if a["require_attachment"] != "off":
            add("missing_evidence_attachment", bool(att), f"{len(att)} tệp đính kèm" if att else "Chưa có tệp bằng chứng đính kèm",
                a["require_attachment"])
        known = {e["sha256"] for e in case["evidence"]}
        lost = [x["name"] for x in att if x["sha256"] not in known]
        add("evidence_integrity", not lost, "Tệp đính kèm khớp băm SHA-256 trong hồ sơ" if not lost else
            "Tệp không còn khớp hồ sơ: " + ", ".join(lost))

        bad = []
        pat = re.compile(a["account_pattern"])
        for t in rows:
            if not isinstance(t.get("amount"), (int, float)) or t["amount"] <= 0:
                bad.append(f"số tiền không hợp lệ ({t.get('tx_key')})")
            if t.get("currency") not in a["currencies"]:
                bad.append(f"tiền tệ lạ «{t.get('currency')}»")
            try:
                datetime.fromisoformat(str(t.get("time")))
            except ValueError:
                bad.append(f"thời điểm sai định dạng «{t.get('time')}»")
            for k in ("from_account", "to_account"):
                if not pat.match(str(t.get(k) or "")):
                    bad.append(f"mã tài khoản sai định dạng «{t.get(k)}»")
        for k, v in c["manual"].items():
            if v and mf.get(k, {}).get("pattern") and not re.match(mf[k]["pattern"], v):
                bad.append(f"{mf[k]['label']} sai định dạng")
        add("format", not bad, "Định dạng hợp lệ" if not bad else "; ".join(dict.fromkeys(bad))[:600])

        # người phê duyệt: hồ sơ phải có phê duyệt của lãnh đạo; báo cáo từ APPROVED trở đi phải có lượt phê duyệt hợp lệ
        case_ok = any(x["decision"] == "approve" for x in case["approvals"])
        add("approver_case", case_ok, "Hồ sơ đã được lãnh đạo phê duyệt kết luận STR" if case_ok else
            "Hồ sơ chưa có phê duyệt của lãnh đạo")
        if r["status"] in ("APPROVED", "READY_FOR_SUBMISSION", "SUBMITTED_SIM", "ARCHIVED"):
            ap = self._approval_of(report_id, r["current_version"])
            add("approver_report", ap is not None, f"Phê duyệt phiên bản v{r['current_version']} bởi {ap['user_id']}"
                if ap else "Thiếu người phê duyệt cho phiên bản hiện tại")

        okc = case["status"] in CASE_STATUS_FOR.get(r["status"], set()) and case["conclusion"] == "STR"
        add("status", r["status"] in self.cfg["statuses"] and okc,
            f"Trạng thái báo cáo «{self.cfg['statuses'].get(r['status'], r['status'])}» khớp hồ sơ «{case['status_label']}»"
            if okc else f"Trạng thái không hợp lệ: báo cáo {r['status']} — hồ sơ {case['status']} / kết luận {case['conclusion']}")

        latest = self.cs._one("SELECT MAX(version) v FROM str_report_versions WHERE report_id=?", (report_id,))["v"]
        intact = content_hash(c) == cur["sha256"]
        stale = [x for x in self.cs._q("SELECT * FROM str_report_reviews WHERE report_id=? AND stage IN ('reviewer','approver') "
                                        "AND decision IN ('review_pass','approve')", (report_id,))
                 if x["version"] != r["current_version"]]
        stale = [x for x in stale if x["review_id"] > self._last_return(report_id)]
        add("version", latest == r["current_version"] and intact and not stale,
            f"Phiên bản v{r['current_version']} là bản mới nhất, băm khớp ({cur['sha256'][:12]})"
            if latest == r["current_version"] and intact and not stale else
            "Phiên bản không nhất quán (băm không khớp, có bản mới hơn, hoặc lượt duyệt thuộc phiên bản khác)")
        return out

    def _last_return(self, report_id) -> int:
        r = self.cs._one("SELECT MAX(review_id) m FROM str_report_reviews WHERE report_id=? AND decision IN "
                         "('review_return','approval_return')", (report_id,))
        return r["m"] or 0

    def _approval_of(self, report_id, version):
        return self.cs._one("SELECT * FROM str_report_reviews WHERE report_id=? AND version=? AND decision='approve' "
                            "AND review_id > ? ORDER BY review_id DESC LIMIT 1", (report_id, version, self._last_return(report_id)))

    def errors(self, report_id: str) -> list[dict]:
        return [c for c in self.audit_check(report_id) if not c["ok"] and c["severity"] == "error"]

    # ------------------------------------------------------------------ vòng duyệt
    def _people(self, report_id, stage, since_return=True) -> set[str]:
        lo = self._last_return(report_id) if since_return else 0
        return {x["user_id"] for x in self.cs._q("SELECT user_id FROM str_report_reviews WHERE report_id=? AND stage=? "
                                                  "AND review_id > ?", (report_id, stage, lo))}

    def _check(self, user: str, r: dict, action: str) -> dict:
        t = self.transitions.get(action)
        if t is None:
            raise WorkflowError(f"Không có hành động {action}.")
        role = self.cs.role(user)
        if role == "system":
            raise PermissionDenied("Hệ thống AI không thực hiện được bước nào của vòng duyệt báo cáo STR.")
        if role not in t["roles"]:
            raise PermissionDenied(f"Vai trò {self.cs.cfg['roles'][role]} không được «{self.cfg['labels'][action]}».")
        if r["status"] not in t["from"]:
            raise WorkflowError(f"Không thể «{self.cfg['labels'][action]}» khi báo cáo đang «{self.cfg['statuses'][r['status']]}».")
        case = self.cs._case(r["case_id"])
        if t.get("assignee_only") and case["assignee_id"] != user:
            raise PermissionDenied("Chỉ cán bộ được phân công hồ sơ mới thực hiện được.")
        rid = r["report_id"]
        authors = {v["edited_by"] for v in self.cs._q("SELECT edited_by FROM str_report_versions WHERE report_id=?", (rid,))}
        if t["stage"] == "reviewer" and user in authors | self.cs._investigators(r["case_id"]):
            raise PermissionDenied("Người lập báo cáo / kết luận điều tra không được tự rà soát.")
        if t["stage"] in ("approver", "submission") and \
                user in authors | self._people(rid, "reviewer", False) | self.cs._investigators(r["case_id"]) | \
                self.cs._reviewers(r["case_id"]):
            raise PermissionDenied("Người lập / rà soát báo cáo hoặc hồ sơ không được phê duyệt / nộp báo cáo.")
        return t

    def available_actions(self, user: str, report_id: str) -> list[dict]:
        r = self._report(report_id)
        out = []
        for a, t in self.transitions.items():
            try:
                self._check(user, r, a)
            except (PermissionDenied, WorkflowError):
                continue
            out.append({"action": a, "label": self.cfg["labels"][a], "requires_reason": bool(t.get("requires_reason")),
                        "gate": bool(t.get("gate"))})
        return out

    def can_edit(self, user: str, report_id: str) -> bool:
        r = self._report(report_id)
        try:
            self._check_editor(user, self.cs._case(r["case_id"]))
        except PermissionDenied:
            return False
        return r["status"] == "DRAFT"

    def act(self, user: str, report_id: str, action: str, reason: str | None = None) -> str:
        with self.cs.lock, self.cs.conn:
            r = self._report(report_id)
            t = self._check(user, r, action)
            if t.get("requires_reason") and not (reason or "").strip():
                raise WorkflowError("Cần ghi lý do / nhận xét.")
            if t.get("gate"):
                errs = self.errors(report_id)
                if errs:
                    raise WorkflowError("Báo cáo chưa qua kiểm tra: " + " | ".join(e["message"] for e in errs))
            self.cs.conn.execute("INSERT INTO str_report_reviews (report_id,version,stage,decision,user_id,reason,created_at) "
                                 "VALUES (?,?,?,?,?,?,?)",
                                 (report_id, r["current_version"], t["stage"], action, user, reason, _now()))
            extra = {}
            if action == "submit_simulated":
                extra["submitted_ref"] = f"SIM-{report_id}-{datetime.now():%Y%m%d%H%M%S}"
            sets = ", ".join(f"{k}=?" for k in ("status", *extra)) + ", updated_at=?"
            self.cs.conn.execute(f"UPDATE str_reports SET {sets} WHERE report_id=?",
                                 (t["to"], *extra.values(), _now(), report_id))
            self.cs._audit(user, r["case_id"], f"str_{action}", "str_status", r["status"], t["to"],
                           f"{report_id} v{r['current_version']}" + (f" · {reason}" if reason else ""))
            if t.get("case_action"):
                self.cs._act(user, r["case_id"], t["case_action"],
                             reason=f"{report_id} — {self.cfg['labels'][action]}" + (f": {reason}" if reason else ""))
        return t["to"]

    # ------------------------------------------------------------------ xuất file
    def record_export(self, user: str, report_id: str, fmt: str, data: bytes) -> str:
        r = self._report(report_id)
        if not self.cs.can_view(user, self.cs._case(r["case_id"])):
            raise PermissionDenied("Không có quyền xem báo cáo này.")
        sha = hashlib.sha256(data).hexdigest()
        with self.cs.lock, self.cs.conn:
            self.cs.conn.execute("INSERT INTO str_exports (report_id,version,format,sha256,size,user_id,created_at) "
                                 "VALUES (?,?,?,?,?,?,?)", (report_id, r["current_version"], fmt, sha, len(data), user, _now()))
            self.cs._audit(user, r["case_id"], "str_export", "format", None, fmt, f"{report_id} v{r['current_version']} · {sha[:12]}")
        return sha


def _rebuild_manual(content: dict, manual: dict, cfg: dict) -> dict:
    """Cập nhật các trường nhập tay trong nội dung hiện có (không dựng lại phần tự động) và tính lại độ đầy đủ."""
    for s in content["sections"].values():
        for f in s["fields"]:
            if f["key"] in manual:
                v = manual[f["key"]]
                f["missing"] = v is None or (isinstance(v, str) and not v.strip())
                f["value"] = None if f["missing"] else v
    req = [(k, f) for k, s in content["sections"].items() for f in s["fields"] if f["required"]]
    missing = [{"section": k, "key": f["key"], "label": f["label"]} for k, f in req if f["missing"]]
    content["completeness"] = {"required": len(req), "filled": len(req) - len(missing), "missing": missing}
    content["meta"]["generated_at"] = content["meta"].get("generated_at")
    return content
