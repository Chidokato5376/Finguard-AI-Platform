"""Xuất báo cáo STR: DOCX (python-docx), PDF (fpdf2), sơ đồ mạng lưới PNG (Pillow), gói ZIP có manifest băm.

Mọi file mang Mã hồ sơ, Mã báo cáo, phiên bản và băm nội dung ở đầu / chân trang, kèm dòng "KHÔNG gửi cơ quan nhà nước
— trạng thái nộp là mô phỏng". Module này KHÔNG có mã mạng: chỉ trả về bytes cho người dùng tải.

Phụ lục: A — giao dịch; B — bằng chứng mạng lưới; C — dòng thời gian điều tra; D — tệp bằng chứng (nội dung tệp nằm trong
gói ZIP, thư mục attachments/, kèm SHA-256).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

LEVEL = {"critical": "Chặn ngay", "medium": "Cần xác minh", "low": "Bình thường"}
MISSING = "[CHƯA ĐẦY ĐỦ]"
NONE = "— (không có dữ liệu)"
STAGE = {"investigator": "Cán bộ lập", "reviewer": "Rà soát", "approver": "Phê duyệt", "submission": "Nộp / lưu trữ"}
DISCLAIMER = ("Bản nháp nội bộ do FinGuard AI 2.0 tổng hợp từ hồ sơ để cán bộ PCRT kiểm tra. KHÔNG phải mẫu biểu chính thức "
              "của NHNN. Hệ thống KHÔNG gửi báo cáo tới NHNN hay cơ quan nào; trạng thái \"đã nộp\" là mô phỏng. "
              "Điểm rủi ro, SHAP và chỉ báo mạng lưới là căn cứ hỗ trợ, không phải kết luận.")
FONT_CANDIDATES = [
    "C:/Windows/Fonts/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
]
BOLD = {"DejaVuSans.ttf": "DejaVuSans-Bold.ttf", "arial.ttf": "arialbd.ttf", "Arial.ttf": "Arial Bold.ttf"}


class ExportUnavailable(RuntimeError):
    """Thiếu thư viện / phông chữ để xuất định dạng này."""


def font_paths() -> tuple[str, str] | None:
    """Phông Unicode có dấu tiếng Việt: (thường, đậm). FINGUARD_PDF_FONT ghi đè."""
    cands = ([os.environ["FINGUARD_PDF_FONT"]] if os.environ.get("FINGUARD_PDF_FONT") else []) + FONT_CANDIDATES
    for p in cands:
        if Path(p).exists():
            b = str(Path(p).with_name(BOLD.get(Path(p).name, Path(p).name)))
            return p, b if Path(b).exists() else p
    return None


def plain(s: str) -> str:
    """Bỏ ký tự ngoài BMP (emoji) mà phông PDF / DOCX không có."""
    return re.sub("[\U00010000-\U0010FFFF]\\s?", "", s)


def _v(x) -> str:
    if x is None:
        return MISSING
    if isinstance(x, bool):
        return "Có" if x else "Không"
    if isinstance(x, float):
        return f"{x:,.2f}"
    return str(x)


def _cell(col, x) -> str:
    if col == "level":
        return LEVEL.get(x, _v(x))
    if col in ("score", "max_score") and isinstance(x, (int, float)):
        return f"{100 * x:.1f}" if x <= 1 else f"{x:.1f}"
    if col in ("amount", "total_in", "total_out") and isinstance(x, (int, float)):
        return f"{x:,.2f}"
    if col == "time":
        return str(x)[:16].replace("T", " ")
    return "" if x is None else _v(x)


COLS = {"time": "Thời điểm", "from_account": "Từ TK", "to_account": "Đến TK", "amount": "Số tiền", "currency": "Tiền tệ",
        "payment_format": "Hình thức", "level": "Mức", "score": "Điểm", "in_case": "Thuộc hồ sơ", "account_id": "Tài khoản",
        "bank": "Ngân hàng", "n_tx": "Số GD", "n_alerts": "Cảnh báo", "max_score": "Điểm cao nhất", "found": "Có trong dữ liệu",
        "total_in": "Tổng vào", "n_in": "Số GD vào", "total_out": "Tổng ra", "n_out": "Số GD ra", "src": "Từ", "dst": "Đến",
        "count": "Số GD"}


# ---------------------------------------------------------------- dữ liệu dẫn xuất dùng chung
def timeline_rows(report: dict, case: dict, users: dict) -> list[dict]:
    """Phụ lục C: sự kiện hồ sơ + ghi chú + duyệt báo cáo + giao dịch, theo thời gian."""
    rows = [{"time": h["created_at"], "kind": "Hồ sơ", "who": users.get(h["actor_id"], h["actor_id"]),
             "text": f"{h['action']}: {h['from_status'] or '—'} → {h['to_status']}" + (f" ({h['reason']})" if h.get("reason") else "")}
            for h in case.get("history", [])]
    rows += [{"time": n["created_at"], "kind": f"Ghi chú · {n['kind']}", "who": users.get(n["author_id"], n["author_id"]),
              "text": n["text"]} for n in case.get("notes", []) if n.get("text")]
    rows += [{"time": x["created_at"], "kind": "Báo cáo STR", "who": users.get(x["user_id"], x["user_id"]),
              "text": f"v{x['version']} {x.get('decision_label') or x['decision']}" + (f" — {x['reason']}" if x.get("reason") else "")}
             for x in report.get("reviews", [])]
    rows += [{"time": str(e["time"]), "kind": "Giao dịch", "who": "", "text": e["text"]}
             for e in report["content"]["sections"]["transaction_timeline"]["events"]]
    return sorted(rows, key=lambda r: str(r["time"]))


def _csv(rows: list[dict], cols: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c) for c in cols})
    return buf.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------- sơ đồ mạng lưới
def network_png(edges: list[dict], highlight=(), max_edges: int = 40, size=(1100, 760)) -> bytes | None:
    if not edges:
        return None
    from PIL import Image, ImageDraw, ImageFont

    import networkx as nx

    top = sorted(edges, key=lambda e: -float(e.get("amount") or 0))[:max_edges]
    g = nx.DiGraph()
    for e in top:
        g.add_edge(e["src"], e["dst"], amount=float(e.get("amount") or 0))
    pos = nx.spring_layout(g, seed=42, k=1.6 / math.sqrt(max(g.number_of_nodes(), 1)))
    W, H = size
    pad, rpad = 40, 200
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    sx = (W - pad - rpad) / ((max(xs) - min(xs)) or 1)
    sy = (H - 2 * pad - 30) / ((max(ys) - min(ys)) or 1)
    P = {n: (pad + (x - min(xs)) * sx, pad + 30 + (y - min(ys)) * sy) for n, (x, y) in pos.items()}
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    fp = font_paths()
    try:
        font = ImageFont.truetype(fp[0], 13) if fp else ImageFont.load_default()
        title = ImageFont.truetype(fp[1], 16) if fp else font
    except OSError:
        font = title = ImageFont.load_default()
    amax = max(e["amount"] for _, _, e in g.edges(data=True)) or 1
    hl = set(highlight)
    for u, v, e in g.edges(data=True):
        (x1, y1), (x2, y2) = P[u], P[v]
        w = 1 + 4 * math.sqrt(e["amount"] / amax)
        ang = math.atan2(y2 - y1, x2 - x1)
        x2b, y2b = x2 - 16 * math.cos(ang), y2 - 16 * math.sin(ang)
        d.line([(x1, y1), (x2b, y2b)], fill=(120, 130, 150), width=int(w))
        a = 10
        d.polygon([(x2b, y2b), (x2b - a * math.cos(ang - 0.4), y2b - a * math.sin(ang - 0.4)),
                   (x2b - a * math.cos(ang + 0.4), y2b - a * math.sin(ang + 0.4))], fill=(90, 100, 120))
    for n, (x, y) in P.items():
        r = 13 if n in hl else 9
        d.ellipse([x - r, y - r, x + r, y + r], fill=(200, 40, 40) if n in hl else (60, 110, 200), outline="black")
        d.text((x + r + 3, y - 7), str(n), fill="black", font=font)
    d.text((pad, 18), f"Sơ đồ dòng tiền quan sát được — {g.number_of_nodes()} tài khoản, {g.number_of_edges()} cạnh"
           + (f" (hiển thị {len(top)}/{len(edges)} cạnh lớn nhất)" if len(edges) > len(top) else ""), fill="black", font=title)
    d.text((pad, H - 26), "Đỏ: tài khoản thuộc hồ sơ · Xanh: đối tác · Độ dày cạnh ~ tổng số tiền", fill=(80, 80, 80), font=font)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


# ---------------------------------------------------------------- DOCX
def _docx_table(doc, rows, cols, max_rows=None):
    shown = rows[:max_rows] if max_rows else rows
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for i, c in enumerate(cols):
        t.rows[0].cells[i].text = COLS.get(c, c)
        for p in t.rows[0].cells[i].paragraphs:
            for run in p.runs:
                run.bold = True
    for r in shown:
        cells = t.add_row().cells
        for i, c in enumerate(cols):
            cells[i].text = _cell(c, r.get(c))
    _shrink(t)
    if max_rows and len(rows) > max_rows:
        doc.add_paragraph(f"(Hiển thị {max_rows}/{len(rows)} dòng — đầy đủ ở phụ lục.)").italic = True


def _shrink(table, pt=8):
    from docx.shared import Pt

    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(pt)


def _fields_docx(doc, fields):
    t = doc.add_table(rows=0, cols=2)
    t.style = "Table Grid"
    for f in fields:
        c = t.add_row().cells
        c[0].text = f["label"] + (" *" if f["required"] else "")
        c[1].text = (MISSING if f["required"] else NONE) if f["missing"] else _v(f["value"])
        if f["missing"] and f["required"]:
            for run in c[1].paragraphs[0].runs:
                run.bold = True
    _shrink(t, 9)


def to_docx(report: dict, case: dict, users: dict, net_png: bytes | None = None, max_rows: int = 25) -> bytes:
    try:
        from docx import Document
        from docx.shared import Cm, Pt
    except ImportError as e:  # pragma: no cover
        raise ExportUnavailable("Chưa cài python-docx.") from e
    c = report["content"]
    S = c["sections"]
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(10)
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(1.8)
    tag = f"{report['case_id']} · {report['report_id']} · v{report['current_version']} · SHA-256 {report['sha256'][:16]}"
    sec.header.paragraphs[0].text = f"{tag} · {report['status_label']}"
    sec.footer.paragraphs[0].text = "KHÔNG gửi cơ quan nhà nước — trạng thái nộp là mô phỏng · FinGuard AI 2.0"
    doc.add_heading("BÁO CÁO GIAO DỊCH ĐÁNG NGỜ (STR) — BẢN NHÁP NỘI BỘ"
                    if report["status"] in ("DRAFT", "UNDER_REVIEW", "PENDING_APPROVAL") else
                    "BÁO CÁO GIAO DỊCH ĐÁNG NGỜ (STR) — BẢN ĐÃ PHÊ DUYỆT NỘI BỘ", 0)
    p = doc.add_paragraph()
    p.add_run(f"Mã báo cáo: {report['report_id']} · Mã hồ sơ: {report['case_id']} · Phiên bản: v{report['current_version']} · "
              f"Trạng thái: {report['status_label']}").bold = True
    if report.get("submitted_ref"):
        doc.add_paragraph(f"Mã nộp MÔ PHỎNG: {report['submitted_ref']} (không phải mã tiếp nhận của NHNN)")
    comp = c["completeness"]
    doc.add_paragraph(f"Độ đầy đủ: {comp['filled']}/{comp['required']} trường bắt buộc. "
                      + (f"Còn thiếu: {', '.join(m['label'] for m in comp['missing'])}." if comp["missing"] else ""))
    doc.add_paragraph(DISCLAIMER).italic = True
    if c["meta"].get("data_basis"):
        doc.add_paragraph(f"Cơ sở dữ liệu: {c['meta']['data_basis']}")

    for key, s in S.items():
        doc.add_heading(s["title"], 1)
        _fields_docx(doc, s["fields"])
        if s.get("note"):
            doc.add_paragraph(s["note"]).italic = True
        if key == "related_transactions" and s["rows"]:
            _docx_table(doc, s["rows"], s["columns"], max_rows)
        if key == "related_accounts" and s["rows"]:
            _docx_table(doc, s["rows"], s["columns"], max_rows)
        if key == "transaction_timeline" and s["events"]:
            for e in s["events"][:max_rows]:
                doc.add_paragraph(f"{_cell('time', e['time'])} — {e['text']}", style="List Bullet")
        if key == "fund_flow_analysis" and s["rows"]:
            _docx_table(doc, s["rows"], s["columns"], 15)
        if key == "network_diagram" and net_png:
            doc.add_picture(io.BytesIO(net_png), width=Cm(17))
        if key in ("suspicious_indicators",) and s["items"]:
            for it in s["items"]:
                doc.add_paragraph(f"[{it.get('source')}] {it.get('text')}", style="List Bullet")
        if key == "investigation_findings" and s["items"]:
            for it in s["items"]:
                doc.add_paragraph(f"{it['time'][:16]} · {it['author']} · {it['kind']}: {it['text']}"
                                  + (f" — đã xác minh: {it['verification']}" if it["verified"] else ""), style="List Bullet")
        if key == "supporting_evidence" and s["items"]:
            for it in s["items"]:
                doc.add_paragraph(f"{it['name']} ({it['size']} B) — SHA-256 {it['sha256']}", style="List Bullet")

    doc.add_heading("Rà soát & phê duyệt báo cáo", 1)
    if report.get("reviews"):
        rows = [{"time": x["created_at"], "stage": STAGE.get(x["stage"], x["stage"]), "decision": x.get("decision_label") or x["decision"], "who": users.get(x["user_id"], x["user_id"]),
                 "version": f"v{x['version']}", "reason": x.get("reason") or ""} for x in report["reviews"]]
        t = doc.add_table(rows=1, cols=6)
        t.style = "Table Grid"
        for i, h in enumerate(["Thời điểm", "Bước", "Quyết định", "Người thực hiện", "Phiên bản", "Lý do"]):
            t.rows[0].cells[i].text = h
        for r in rows:
            cells = t.add_row().cells
            for i, k in enumerate(["time", "stage", "decision", "who", "version", "reason"]):
                cells[i].text = str(r[k])[:300]
        _shrink(t)
    else:
        doc.add_paragraph(f"{MISSING} Chưa có lượt rà soát / phê duyệt nào.")

    doc.add_page_break()
    doc.add_heading("Phụ lục A — Giao dịch", 1)
    tx = S["related_transactions"]
    _docx_table(doc, tx["rows"], tx["columns"]) if tx["rows"] else doc.add_paragraph(MISSING)
    doc.add_heading("Phụ lục B — Bằng chứng mạng lưới", 1)
    nd = S["network_diagram"]
    if net_png:
        doc.add_picture(io.BytesIO(net_png), width=Cm(17))
    pairs = S["fund_flow_analysis"]["pairs"]
    _docx_table(doc, pairs, ["src", "dst", "amount", "count", "currency"]) if pairs else doc.add_paragraph(MISSING)
    for f in nd["fields"]:
        if not f["missing"]:
            doc.add_paragraph(f"{f['label']}: {_v(f['value'])}")
    doc.add_heading("Phụ lục C — Dòng thời gian điều tra", 1)
    for r in timeline_rows(report, case, users):
        doc.add_paragraph(f"{str(r['time'])[:16].replace('T', ' ')} · {r['kind']}" + (f" · {r['who']}" if r["who"] else "")
                          + f": {r['text']}", style="List Bullet")
    doc.add_heading("Phụ lục D — Tệp bằng chứng", 1)
    items = S["supporting_evidence"]["items"]
    if items:
        for it in items:
            doc.add_paragraph(f"attachments/{it['evidence_id']}_{it['name']} — {it['size']} B — SHA-256 {it['sha256']}",
                              style="List Bullet")
        doc.add_paragraph("Nội dung tệp nằm trong gói ZIP xuất kèm; đối chiếu SHA-256 với manifest.json.")
    else:
        doc.add_paragraph(f"{MISSING} Chưa có tệp đính kèm.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- PDF
def to_pdf(report: dict, case: dict, users: dict, net_png: bytes | None = None, max_rows: int = 25) -> bytes:
    try:
        from fpdf import FPDF
        from fpdf.fonts import FontFace
    except ImportError as e:  # pragma: no cover
        raise ExportUnavailable("Chưa cài fpdf2.") from e
    fp = font_paths()
    if not fp:
        raise ExportUnavailable("Không tìm thấy phông Unicode (DejaVu Sans / Arial). Cài fonts-dejavu-core hoặc đặt "
                                "FINGUARD_PDF_FONT.")
    c = report["content"]
    S = c["sections"]
    tag = f"{report['case_id']} · {report['report_id']} · v{report['current_version']} · SHA-256 {report['sha256'][:16]}"

    class PDF(FPDF):
        def header(self):
            self.set_font("U", size=7)
            self.set_text_color(90)
            self.cell(0, 4, f"{tag} · {report['status_label']}", align="R", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0)

        def footer(self):
            self.set_y(-12)
            self.set_font("U", size=7)
            self.set_text_color(90)
            self.cell(0, 5, f"KHÔNG gửi cơ quan nhà nước — trạng thái nộp là mô phỏng · trang {self.page_no()}/{{nb}}", align="C")
            self.set_text_color(0)

    pdf = PDF(format="A4")
    pdf.add_font("U", "", fp[0])
    pdf.add_font("U", "B", fp[1])
    pdf.set_auto_page_break(True, 15)
    pdf.set_margins(14, 12, 14)
    pdf.add_page()
    W = pdf.epw

    def h(text, size=12):
        pdf.ln(2)
        pdf.set_font("U", "B", size)
        pdf.multi_cell(W, 6, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("U", "", 9)

    def para(text, size=9, italic=False):
        text = plain(text)
        pdf.set_font("U", "", size)
        if italic:
            pdf.set_text_color(80)
        pdf.multi_cell(W, 4.6, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0)

    def table(rows, cols, widths=None, size=7):
        if not rows:
            para(MISSING)
            return
        pdf.set_font("U", "", size)
        with pdf.table(col_widths=widths, text_align="LEFT", line_height=3.8,
                       headings_style=FontFace(emphasis="BOLD", fill_color=(230, 233, 240))) as t:
            hr = t.row()
            for col in cols:
                hr.cell(COLS.get(col, col))
            for r in rows:
                rr = t.row()
                for col in cols:
                    rr.cell(plain(_cell(col, r.get(col)))[:200])

    def fields(fs):
        pdf.set_font("U", "", 8)
        with pdf.table(col_widths=(35, 65), text_align="LEFT", line_height=4, first_row_as_headings=False) as t:
            for f in fs:
                r = t.row()
                r.cell(f["label"] + (" *" if f["required"] else ""))
                r.cell((MISSING if f["required"] else NONE) if f["missing"] else plain(_v(f["value"]))[:1500],
                       style=FontFace(emphasis="BOLD", color=(170, 0, 0)) if f["missing"] and f["required"] else None)

    h("BÁO CÁO GIAO DỊCH ĐÁNG NGỜ (STR) — " + ("BẢN NHÁP NỘI BỘ" if report["status"] in
                                              ("DRAFT", "UNDER_REVIEW", "PENDING_APPROVAL") else "BẢN ĐÃ PHÊ DUYỆT NỘI BỘ"), 14)
    para(f"Mã báo cáo: {report['report_id']} · Mã hồ sơ: {report['case_id']} · Phiên bản v{report['current_version']} · "
         f"Trạng thái: {report['status_label']}", 10)
    if report.get("submitted_ref"):
        para(f"Mã nộp MÔ PHỎNG: {report['submitted_ref']} (không phải mã tiếp nhận của NHNN)")
    comp = c["completeness"]
    para(f"Độ đầy đủ: {comp['filled']}/{comp['required']} trường bắt buộc."
         + (f" Còn thiếu: {', '.join(m['label'] for m in comp['missing'])}." if comp["missing"] else ""))
    para(DISCLAIMER, 8, True)
    if c["meta"].get("data_basis"):
        para(f"Cơ sở dữ liệu: {c['meta']['data_basis']}", 8)

    for key, s in S.items():
        h(s["title"])
        fields(s["fields"])
        if s.get("note"):
            para(s["note"], 8, True)
        if key == "related_transactions" and s["rows"]:
            table(s["rows"][:max_rows], s["columns"], (14, 21, 21, 11, 9, 10, 6, 8))
        if key == "related_accounts" and s["rows"]:
            table(s["rows"][:max_rows], s["columns"])
        if key == "transaction_timeline":
            for e in s["events"][:max_rows]:
                para(f"• {_cell('time', e['time'])} — {e['text']}", 8)
        if key == "fund_flow_analysis" and s["rows"]:
            table(s["rows"][:15], s["columns"])
        if key == "network_diagram" and net_png:
            pdf.image(io.BytesIO(net_png), w=W)
        if key == "suspicious_indicators":
            for it in s["items"]:
                para(f"• [{it.get('source')}] {it.get('text')}", 8)
        if key == "investigation_findings":
            for it in s["items"]:
                para(f"• {it['time'][:16]} · {it['author']} · {it['kind']}: {it['text']}"
                     + (f" — đã xác minh: {it['verification']}" if it["verified"] else ""), 8)
        if key == "supporting_evidence":
            for it in s["items"]:
                para(f"• {it['name']} ({it['size']} B) — SHA-256 {it['sha256']}", 8)

    h("Rà soát & phê duyệt báo cáo")
    rv = [{"time": x["created_at"], "stage": STAGE.get(x["stage"], x["stage"]), "decision": x.get("decision_label") or x["decision"], "who": users.get(x["user_id"], x["user_id"]),
           "version": f"v{x['version']}", "reason": x.get("reason") or ""} for x in report.get("reviews", [])]
    COLS.update(stage="Bước", decision="Quyết định", who="Người thực hiện", version="Phiên bản", reason="Lý do")
    table(rv, ["time", "stage", "decision", "who", "version", "reason"], (16, 12, 16, 18, 8, 30))

    pdf.add_page()
    h("Phụ lục A — Giao dịch")
    tx = S["related_transactions"]
    table(tx["rows"], tx["columns"], (14, 21, 21, 11, 9, 10, 6, 8))
    h("Phụ lục B — Bằng chứng mạng lưới")
    if net_png:
        pdf.image(io.BytesIO(net_png), w=W)
    table(S["fund_flow_analysis"]["pairs"], ["src", "dst", "amount", "count", "currency"])
    for f in S["network_diagram"]["fields"]:
        if not f["missing"]:
            para(f"{f['label']}: {_v(f['value'])}", 8)
    h("Phụ lục C — Dòng thời gian điều tra")
    for r in timeline_rows(report, case, users):
        para(f"• {str(r['time'])[:16].replace('T', ' ')} · {r['kind']}" + (f" · {r['who']}" if r["who"] else "")
             + f": {r['text']}", 8)
    h("Phụ lục D — Tệp bằng chứng")
    items = S["supporting_evidence"]["items"]
    for it in items:
        para(f"• attachments/{it['evidence_id']}_{it['name']} — {it['size']} B — SHA-256 {it['sha256']}", 8)
    para("Nội dung tệp nằm trong gói ZIP xuất kèm; đối chiếu SHA-256 với manifest.json." if items
         else f"{MISSING} Chưa có tệp đính kèm.", 8)
    return bytes(pdf.output())


# ---------------------------------------------------------------- gói ZIP
def package_zip(report: dict, case: dict, users: dict, attachments: dict[int, bytes], net_png: bytes | None = None,
                docx: bytes | None = None, pdf: bytes | None = None) -> bytes:
    """Gói hồ sơ báo cáo: báo cáo, phụ lục CSV, sơ đồ, tệp bằng chứng, manifest.json (băm từng file, liên kết Case ID)."""
    S = report["content"]["sections"]
    rid = report["report_id"]
    files: dict[str, bytes] = {}
    if docx:
        files[f"{rid}_v{report['current_version']}.docx"] = docx
    if pdf:
        files[f"{rid}_v{report['current_version']}.pdf"] = pdf
    files["content.json"] = json.dumps(report["content"], ensure_ascii=False, indent=1, default=str).encode("utf-8")
    tx = S["related_transactions"]
    files["appendix_A_transactions.csv"] = _csv(tx["rows"], tx["columns"] + ["tx_key", "from_bank", "to_bank"])
    files["appendix_B_network_edges.csv"] = _csv(S["fund_flow_analysis"]["pairs"], ["src", "dst", "amount", "count", "currency"])
    if net_png:
        files["appendix_B_network.png"] = net_png
    files["appendix_C_timeline.csv"] = _csv(timeline_rows(report, case, users), ["time", "kind", "who", "text"])
    for it in S["supporting_evidence"]["items"]:
        data = attachments.get(it["evidence_id"])
        if data is not None:
            files[f"attachments/{it['evidence_id']}_{it['name']}"] = data
    manifest = {
        "case_id": report["case_id"], "report_id": rid, "version": report["current_version"],
        "status": report["status"], "content_sha256": report["sha256"], "submitted_ref": report.get("submitted_ref"),
        "generated_at": datetime.now().isoformat(timespec="seconds"), "disclaimer": DISCLAIMER,
        "files": {k: {"sha256": hashlib.sha256(v).hexdigest(), "size": len(v)} for k, v in files.items()},
        "attachments_expected": {f"attachments/{it['evidence_id']}_{it['name']}": it["sha256"]
                                 for it in S["supporting_evidence"]["items"]},
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(f"{rid}/{k}", v)
        z.writestr(f"{rid}/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    return buf.getvalue()


# ---------------------------------------------------------------- mẫu trống
def template_docx(cfg: dict) -> bytes:
    """Mẫu STR nội bộ (11 nhóm + phụ lục), đánh dấu trường tự động / nhập tay. Dùng cho tài liệu Phase 7."""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)
    doc.sections[0].header.paragraphs[0].text = "[Mã hồ sơ] · [Mã báo cáo] · v[n] · SHA-256 [băm nội dung] · [Trạng thái]"
    doc.sections[0].footer.paragraphs[0].text = "KHÔNG gửi cơ quan nhà nước — trạng thái nộp là mô phỏng · FinGuard AI 2.0"
    doc.add_heading("MẪU BÁO CÁO GIAO DỊCH ĐÁNG NGỜ (STR) — NỘI BỘ FINGUARD AI 2.0", 0)
    doc.add_paragraph(DISCLAIMER).italic = True
    doc.add_paragraph("Ký hiệu: [Tự động] — lấy từ hồ sơ / dữ liệu đã chấm điểm; [Cán bộ nhập] — hệ thống không có dữ liệu, "
                      "cán bộ điều tra nhập; * — bắt buộc. Trường bắt buộc còn trống hiển thị " + MISSING + " và chặn trình duyệt.")
    manual = {m["key"]: m for m in cfg["manual_fields"]}
    auto = {
        "case_information": ["Mã hồ sơ *", "Tiêu đề *", "Mức ưu tiên *", "Trạng thái hồ sơ *", "Ngày tiếp nhận *", "Hạn xử lý",
                             "Cán bộ điều tra phụ trách *", "Kết luận hồ sơ *"],
        "reporting_source": ["Nguồn tiếp nhận *", "Mã tham chiếu / số văn bản (* với yêu cầu cơ quan, phát hiện nội bộ)",
                             "Chi tiết tiếp nhận", "Cảnh báo liên kết (* với phát hiện nội bộ)"],
        "related_transactions": ["Bảng giao dịch: thời điểm, từ / đến tài khoản, số tiền, tiền tệ, hình thức, mức, điểm, thuộc hồ sơ"],
        "related_accounts": ["Bảng tài khoản: ngân hàng, số giao dịch, số cảnh báo, điểm cao nhất, có trong dữ liệu"],
        "transaction_timeline": ["Giao dịch đầu *", "Giao dịch cuối *", "Khoảng thời gian", "Danh sách sự kiện theo thời gian"],
        "fund_flow_analysis": ["Tổng vào / ra theo tài khoản", "Các cặp chuyển tiền quan sát được"],
        "network_diagram": ["Sơ đồ (ảnh)", "Số tài khoản / cạnh *", "Mạng con Phase 4", "Cụm cảnh báo"],
        "suspicious_indicators": ["Dấu hiệu từ mô hình (SHAP), mạng lưới, quy tắc"],
        "investigation_findings": ["Kết quả điều tra (hồ sơ) *", "Ghi chú điều tra & kết quả xác minh"],
        "investigator_assessment": ["Cán bộ kết luận *", "Đề xuất *", "Căn cứ *", "Cán bộ rà soát hồ sơ *", "Nhận xét rà soát",
                                    "Lãnh đạo phê duyệt hồ sơ *", "Ý kiến phê duyệt"],
        "supporting_evidence": ["Tệp đính kèm (tên, kích thước, SHA-256)", "Mục đã xác minh"],
    }
    where = {"subject_name": "case_information", "subject_id": "case_information", "subject_address": "case_information",
             "relationship": "case_information", "suspicion_reason": "suspicious_indicators",
             "narrative": "investigation_findings", "actions_taken": "investigation_findings"}
    for key, title in cfg["sections"].items():
        doc.add_heading(title, 1)
        t = doc.add_table(rows=0, cols=2)
        t.style = "Table Grid"
        for a in auto[key]:
            r = t.add_row().cells
            r[0].text, r[1].text = a, "[Tự động]"
        for k, m in manual.items():
            if where[k] == key:
                r = t.add_row().cells
                r[0].text, r[1].text = m["label"] + (" *" if m["required"] else ""), "[Cán bộ nhập]"
    doc.add_heading("Rà soát & phê duyệt báo cáo", 1)
    doc.add_paragraph("Cán bộ lập kiểm tra → Cán bộ rà soát → Lãnh đạo phê duyệt → Chốt bản sẵn sàng nộp → Nộp (MÔ PHỎNG) → "
                      "Lưu trữ. Mỗi bước ghi người, thời điểm, phiên bản, lý do.")
    for t in ["Phụ lục A — Giao dịch", "Phụ lục B — Bằng chứng mạng lưới", "Phụ lục C — Dòng thời gian điều tra",
              "Phụ lục D — Tệp bằng chứng (trong gói ZIP, kèm SHA-256)"]:
        doc.add_heading(t, 1)
        doc.add_paragraph("[Tự động]")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
