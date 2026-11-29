# STR Reporting Specification — FA 2.0 Phase 7 (Tasks 1, 2, 3, 6)

*Mã: `src/reporting/` (builder, service, export) · cấu hình: `config/fa2_str_reporting.yaml` · giao diện: trang **Báo cáo STR** và tab «Báo cáo STR» của **Hồ sơ vụ việc** · mẫu: [`str_template.docx`](str_template.docx).*

> Cấu trúc báo cáo là **cấu trúc nội bộ theo 11 nhóm của đặc tả FA 2.0**, KHÔNG phải mẫu biểu chính thức của NHNN. Khi triển khai cần đối chiếu mẫu báo cáo giao dịch đáng ngờ theo văn bản hướng dẫn hiện hành. Hệ thống **không gửi** báo cáo tới NHNN hay cơ quan nào: trạng thái «Đã nộp» là mô phỏng.

## 1. Vị trí trong quy trình

```
Hồ sơ: … → PENDING_APPROVAL ─approve─► APPROVED ─start_str_draft─► STR_DRAFTING ─────────────► REPORTED ─► CLOSED
                                                                       │                         ▲             ▲
Báo cáo:                                    tạo bản nháp (cán bộ được giao)                      │             │
  DRAFT ─► UNDER_REVIEW ─► PENDING_APPROVAL ─► APPROVED ─► READY_FOR_SUBMISSION ─► SUBMITTED_SIM ┘ ─► ARCHIVED ┘
    ▲            │                 │
    └────────────┴─────────────────┘  trả về để sửa (lý do bắt buộc) → phiên bản mới → duyệt lại từ đầu
```

- Bản nháp chỉ tạo được khi hồ sơ đã có **kết luận STR được lãnh đạo phê duyệt** và đang ở «Đang lập STR». Người tạo là **cán bộ điều tra được phân công**; hệ thống AI không tự lập.
- Mỗi hồ sơ có tối đa **một báo cáo đang hoạt động**.
- `mark_reported` và `archive` của hồ sơ **bị khóa** ở `CaseService`. Chúng chỉ chạy kèm bước «Nộp (mô phỏng)» và «Lưu trữ» của báo cáo, trong cùng một giao dịch CSDL. Vì vậy hồ sơ không thể ở trạng thái «Đã báo cáo» khi báo cáo chưa được duyệt.

## 2. Task 1 — Bản nháp từ hồ sơ (11 nhóm)

| # | Nhóm | Lấy từ | Trường bắt buộc |
|---|---|---|---|
| 1 | Thông tin hồ sơ | `cases` + **cán bộ nhập** KYC | mã, tiêu đề, ưu tiên, trạng thái, ngày nhận, cán bộ, kết luận; tên, số định danh, địa chỉ đối tượng |
| 2 | Nguồn báo cáo | nguồn, `source_ref`, `source_detail`, cảnh báo liên kết | nguồn; số văn bản (yêu cầu cơ quan, phát hiện nội bộ); cảnh báo (phát hiện nội bộ) |
| 3 | Giao dịch liên quan | giao dịch thuộc hồ sơ + giao dịch bị cảnh báo của tài khoản trong hồ sơ (tối đa 300) | số giao dịch ≥ 1 |
| 4 | Tài khoản liên quan | `case_accounts` + rủi ro theo tài khoản; `found = False` khi không có trong dữ liệu | số tài khoản |
| 5 | Dòng thời gian giao dịch | mục 3, theo thời gian | giao dịch đầu / cuối |
| 6 | Phân tích dòng tiền | tổng vào / ra theo tài khoản, các cặp chuyển tiền **quan sát được** | số cặp |
| 7 | Sơ đồ mạng lưới | ảnh PNG vẽ từ mục 3; mạng con Phase 4; cụm cảnh báo | — |
| 8 | Dấu hiệu đáng ngờ | SHAP (mô hình), mạng con / cụm (mạng lưới) + **lý do nghi ngờ do cán bộ ghi** | lý do nghi ngờ |
| 9 | Kết quả điều tra | `findings`, ghi chú + kết quả xác minh + **mô tả của cán bộ** | kết quả điều tra, mô tả hành vi |
| 10 | Đánh giá của cán bộ | `case_decisions`, `approval_records` | cán bộ kết luận, đề xuất, căn cứ, rà soát, lãnh đạo phê duyệt |
| 11 | Bằng chứng hỗ trợ | `investigation_evidence` (tên, kích thước, SHA-256), mục đã xác minh | — (thiếu tệp: cảnh báo) |

**Không suy diễn, không tự điền:**
- Trường không có dữ liệu mang `missing = True`, giá trị `None`.
- Trên giao diện và file xuất, trường đó hiển thị **«⚠ CHƯA ĐẦY ĐỦ»** (bắt buộc) hoặc «— không có dữ liệu» (không bắt buộc).
- AMLWorld không có tên, giấy tờ hay địa chỉ, nên 7 trường KYC / nhận định **luôn để cán bộ nhập** (`manual_fields`). Có test khẳng định tên đối tượng của bản nháp v1 là `None`.
- **Không** đưa nhãn rửa tiền hay kiểu hình của bộ dữ liệu (`label`, `laundering_pattern`) vào báo cáo; chỉ dùng điểm và mức của mô hình.
- Mỗi nhóm có ghi chú giới hạn. Ví dụ dòng tiền chỉ là dòng tiền quan sát được (không có số dư), và chỉ báo mạng lưới không phải xác suất.

## 3. Task 2 — Rà soát có con người

| Bước | Hành động | Vai trò | Kiểm tra báo cáo | Lý do |
|---|---|---|---|---|
| Investigator Review | `submit_for_review` | cán bộ được phân công | ✔ | ✔ (xác nhận đã kiểm tra) |
| Reviewer Assessment | `review_pass` / `review_return` | rà soát | ✔ / — | ✔ |
| Authorized Approval | `approve` / `approval_return` | lãnh đạo | ✔ / — | ✔ |
| Chốt bản | `mark_ready` | lãnh đạo | ✔ | — |
| Nộp (mô phỏng) | `submit_simulated` | lãnh đạo | ✔ | ✔ |
| Lưu trữ | `archive` | lãnh đạo | — | — |

- **Chỉnh sửa:** chỉ cán bộ được phân công, chỉ khi báo cáo ở «Bản nháp». Có hai cách:
  - `edit`: sửa trường nhập tay;
  - `refresh`: dựng lại phần tự động từ hồ sơ hiện tại, giữ trường nhập tay.

  Nếu nội dung không đổi thì không tạo phiên bản mới.
- **Yêu cầu bổ sung:** người rà soát hoặc lãnh đạo trả về «Bản nháp», lý do bắt buộc. Sau khi trả về, mọi lượt duyệt cũ hết hiệu lực: phiên bản mới phải qua rà soát và phê duyệt lại (có test).
- **Phiên bản:**
  - `str_report_versions` lưu nội dung JSON và SHA-256, kèm người sửa, ghi chú thay đổi và thời điểm.
  - Trang có bảng so sánh từng trường giữa hai phiên bản.
- **Nhiều mắt:**
  - Người lập báo cáo hoặc người kết luận điều tra không được rà soát.
  - Người lập, người rà soát báo cáo, hay người đã điều tra hoặc rà soát hồ sơ không được phê duyệt, chốt hay nộp.
  - Quy tắc dựa trên lịch sử thao tác, nên vẫn đúng khi người đó được đổi vai trò (có test).
- **AI:** vai trò `system` không có bước nào (`available_actions("system") == []`).

## 4. Task 3 — Xuất báo cáo

| Định dạng | Nội dung |
|---|---|
| **DOCX** (python-docx) | Thân báo cáo 11 nhóm, bảng rà soát và phê duyệt, phụ lục A–D, ảnh sơ đồ |
| **PDF** (fpdf2, phông DejaVu Sans / Arial có dấu) | Như DOCX, số trang «trang x/n» |
| **Gói ZIP** | DOCX, PDF, `content.json`, `appendix_A_transactions.csv`, `appendix_B_network_edges.csv`, `appendix_B_network.png`, `appendix_C_timeline.csv`, `attachments/<id>_<tên>`, `manifest.json` |

- **Phụ lục:**
  - A — toàn bộ giao dịch;
  - B — bằng chứng mạng lưới (sơ đồ, các cặp chuyển tiền, mạng con, cụm);
  - C — dòng thời gian điều tra: sự kiện hồ sơ, ghi chú, lượt duyệt báo cáo, giao dịch, theo thời gian;
  - D — tệp bằng chứng kèm SHA-256.
- **Liên kết Case ID:**
  - Đầu trang mọi file ghi «Mã hồ sơ · Mã báo cáo · v · SHA-256 nội dung · trạng thái».
  - `manifest.json` ghi `case_id`, `report_id`, phiên bản, băm nội dung, mã nộp mô phỏng và SHA-256 từng file. Tệp bằng chứng được đối chiếu với băm lưu trong hồ sơ.
- **Nhật ký xuất:** mỗi lần tạo file ghi `str_exports` (định dạng, phiên bản, SHA-256, kích thước, người, lúc) và `audit_log`. Bảng này chỉ ghi thêm.
- **Phông chữ cho PDF:** cần phông Unicode. Trên Windows dùng `C:\Windows\Fonts\DejaVuSans.ttf` hoặc `arial.ttf`; trên Linux cài `fonts-dejavu-core` (`packages.txt` ở gốc repository cho Streamlit Cloud). Nếu thiếu phông, PDF báo lỗi rõ ràng, còn DOCX và ZIP vẫn xuất được.

## 5. Task 6 — Kiểm tra báo cáo

`STRService.audit_check()` chạy ở mọi bước có gate. Lỗi mức `error` chặn chuyển bước; mức `warning` chỉ nhắc.

| Kiểm tra | Mã | Mức | Nội dung |
|---|---|---|---|
| Thiếu thông tin | `missing_info`, `missing_info_length` | error | Trường bắt buộc trống; mô tả hoặc lý do ngắn hơn `min_length` |
| Thiếu bằng chứng | `missing_evidence_transactions`, `missing_evidence_attachment`, `evidence_integrity` | error / warning / error | Ít hơn `min_transactions` giao dịch; chưa có tệp đính kèm (cấu hình: error / warning / off); tệp trong báo cáo không còn khớp SHA-256 trong hồ sơ |
| Sai định dạng | `format` | error | Số tiền ≤ 0 hoặc không phải số, tiền tệ ngoài danh sách, thời điểm không phải ISO, mã tài khoản sai mẫu, số định danh sai mẫu |
| Thiếu người phê duyệt | `approver_case`, `approver_report` | error | Hồ sơ chưa có phê duyệt kết luận; từ «Đã phê duyệt» trở đi phải có lượt phê duyệt hợp lệ cho đúng phiên bản hiện tại |
| Trạng thái không hợp lệ | `status` | error | Trạng thái báo cáo phải khớp trạng thái hồ sơ (DRAFT…READY ↔ STR_DRAFTING; SUBMITTED ↔ REPORTED; ARCHIVED ↔ CLOSED) và kết luận phải là STR |
| Phiên bản | `version` | error | Phiên bản hiện tại là bản mới nhất, băm nội dung khớp, không còn lượt duyệt của phiên bản khác sau lần trả về gần nhất |

## 6. Lưu trữ (bổ sung vào CSDL Phase 6)

| Bảng | Khóa | Ghi chú |
|---|---|---|
| `str_reports` | `report_id` (`STR-<số hồ sơ>-<nn>`) → `cases` | Trạng thái, phiên bản hiện tại, mã nộp mô phỏng |
| `str_report_versions` | (`report_id`, `version`) | Nội dung JSON + SHA-256. **Chỉ ghi thêm** (trigger) |
| `str_report_reviews` | `review_id` | Bước, quyết định, người, phiên bản, lý do. **Chỉ ghi thêm** |
| `str_exports` | `export_id` | Định dạng, phiên bản, SHA-256, kích thước. **Chỉ ghi thêm** |

CSDL cũ tự có bảng mới khi mở (`CREATE TABLE IF NOT EXISTS`). Mọi thao tác ghi `audit_log` với hành động `str_*`.

## 7. Giới hạn

- **Không phải mẫu biểu NHNN.** Trường, mã và cách nộp thật phải đối chiếu văn bản hiện hành. Nộp thật cần kênh do NHNN quy định, có ký số, và nằm ngoài phạm vi prototype.
- Dữ liệu giao dịch là AMLWorld (mô phỏng); không có KYC thật.
- Sơ đồ PNG hiển thị tối đa 40 cạnh lớn nhất; đầy đủ ở phụ lục B (CSV).
