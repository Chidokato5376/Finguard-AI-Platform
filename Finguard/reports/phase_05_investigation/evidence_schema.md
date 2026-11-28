# Evidence Schema — Tóm tắt bằng chứng (FA 2.0 Phase 5, Task 4)

*Sinh bởi `investigation.evidence_summary(accounts, keys, focus_tx)`; xuất Markdown bằng `investigation.evidence_markdown(ev, title)`.*

## 1. Nguyên tắc

1. Mỗi khẳng định trỏ về **giao dịch cụ thể** qua khóa `B<ngân hàng>_<tài khoản gửi>|B<ngân hàng>_<tài khoản nhận>|YYYY-MM-DDTHH:MM|số tiền gốc`, hoặc về **mã mạng con** (`FI-`, `FO-`, `RL-`, `GS-`, `CH-` + 10 ký tự SHA-1).
2. Không sinh nội dung ngoài dữ liệu: không đoán danh tính, nghề nghiệp, mục đích giao dịch.
3. Nhãn AMLWorld và kiểu hình **không** được đưa vào bản tóm tắt. Chúng chỉ dùng để kiểm chứng ở chế độ demo (nút "Hiện nhãn thật" của các trang khác).
4. Luôn có mục **Giới hạn & thông tin còn thiếu**.

## 2. Cấu trúc (8 mục)

| # | Khóa | Kiểu | Nội dung | Căn cứ |
|---|---|---|---|---|
| 1 | `detection_reason` | list[{text, keys}] | Mức, điểm hệ thống, xác suất ước tính của giao dịch trọng tâm (nếu có); tối đa 3 mạng con chứa chủ thể (loại, số tài khoản, số GD, chỉ báo rủi ro mạng lưới, ghi rõ "chỉ báo, không phải xác suất") | khóa giao dịch, ≤ 20 mỗi mục |
| 2 | `relevant_transactions` | DataFrame | 15 giao dịch điểm cao nhất của các tài khoản trọng tâm: thời điểm, gửi, nhận, số tiền, tiền tệ, USD, mức, các loại mạng con chứa giao dịch | `key` |
| 3 | `inflow_evidence` | dict | Tiền **vào** tài khoản trọng tâm đầu tiên: số GD, số nguồn, USD, khoảng thời gian, HHI theo nguồn | khóa (≤ 20) |
| 4 | `rapid_transfer_evidence` | list[{text, subgraph}] | Mạng con RELAY: số lần nhận-rồi-chuyển, thời gian giữ tiền trung vị / ngắn nhất, USD ra/vào, số nguồn → đích. Mạng con CHAIN: số tầng, tài khoản, GD, USD, có bị cắt không | mã mạng con |
| 5 | `outflow_evidence` | dict | Tiền **ra** từ tài khoản trọng tâm: như mục 3, theo đích | khóa (≤ 20) |
| 6 | `network_evidence` | list[dict] | ≤ 10 mạng con: mã, loại, chỉ báo, số tài khoản, số GD, số GD cảnh báo, khoảng thời gian | mã mạng con |
| 7 | `model_explanation` | {text, keys} hoặc None | 5 yếu tố SHAP đẩy rủi ro lên của giao dịch trọng tâm (nếu nằm trong khung có đặc trưng) | khóa giao dịch |
| 8 | `limitations` | list[str] | 7 giới hạn cố định + giới hạn theo ngữ cảnh ("không có SHAP…", "không có mạng con…") | — |

### Giới hạn cố định (mục 8)

1. Dữ liệu AMLWorld là dữ liệu MÔ PHỎNG của IBM.
2. Không có số dư, nên không khẳng định được tiền ra chính là tiền vào.
3. Thời điểm chỉ chính xác tới phút; giao dịch cùng phút không được nối với nhau.
4. Không có KYC, nghề nghiệp, thiết bị, IP. Cán bộ cần bổ sung từ hệ thống nội bộ.
5. Mạng lưới chỉ dựng trên tập validation (12/09 14:19 → 15/09 01:24/2022).
6. SHAP chỉ có cho giao dịch trong khung 3 giờ và chỉ giải thích phần GBDT (95% điểm).
7. Điểm, mạng con và SHAP là căn cứ hỗ trợ, không phải bằng chứng pháp lý hay kết luận rửa tiền.

## 3. Ví dụ (cảnh báo TX-210258, rút gọn)

```
## 1. Lý do phát hiện
- Giao dịch ở mức Chặn ngay: điểm hệ thống 99,963, xác suất ước tính 92,4%.
- Thuộc mạng con FO-4D764B4DE6 — Phân tán (FAN-OUT), 11 tài khoản, 17 giao dịch, chỉ báo rủi ro mạng lưới 1,000
  (chỉ báo, không phải xác suất).
- Thuộc mạng con RL-3EB421EB72 — Trung gian chuyển tiếp, 9 tài khoản, 13 giao dịch, …
## 6. Bằng chứng mạng lưới
- 20 mạng con: Trung gian chuyển tiếp ×6 · Phân tán ×5 · Chuỗi nhiều tầng ×5 · Gom tiền ×3 · Gom rồi tỏa ×1
## 8. Giới hạn & thông tin còn thiếu
- Dữ liệu AMLWorld là dữ liệu MÔ PHỎNG …
```

## 4. Lưu trong hồ sơ

Nút "Đính kèm vào hồ sơ" tạo một ghi chú loại **Bằng chứng đính kèm**, với tệp `tom_tat_bang_chung.md`. Ghi chú này lưu kích thước và SHA-256 của tệp, tham chiếu tới 5 mạng con hàng đầu, và được ghi vào nhật ký hồ sơ. Phase 7 sẽ dùng các ghi chú này để điền mục *Supporting Evidence* của dự thảo STR.
