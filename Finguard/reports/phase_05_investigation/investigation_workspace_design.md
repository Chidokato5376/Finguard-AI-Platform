# Investigation Workspace — Thiết kế (FA 2.0 Phase 5)

*Trang web: **Nghiệp vụ PCRT → Investigation Workspace** (`prototype/views/investigation.py`). Logic: `prototype/investigation.py` (không phụ thuộc Streamlit, có test). Dữ liệu: gói web hiện có + gói mạng lưới `prototype/bundle/network/` (dựng bằng `scripts/build_network_bundle.py`, ~10 MB).*

## 1. Mục tiêu và nguyên tắc

- Nâng cấp giao diện sẵn có thành **không gian điều tra** cho cán bộ PCRT, giữ nguyên Streamlit và kiến trúc cũ. Thêm 1 trang mới, cộng nút liên kết từ Alert Center và Hồ sơ vụ việc.
- Mọi bằng chứng **gắn với giao dịch cụ thể**: khóa ổn định `gửi|nhận|thời điểm|số tiền`.
- **Không tạo thông tin giả** và không kết luận vượt quá dữ liệu. Mỗi bản tóm tắt đều có mục *Giới hạn & thông tin còn thiếu*.
- Phong cách ngân hàng: nền tối, ít trang trí, mật độ thông tin cao, màu mang nghĩa nhất quán (đỏ 🔴, vàng 🟡, xám bình thường; màu vai trò tài khoản; màu loại mẫu).

## 2. Luồng sử dụng

```
Alert Center ──"🕵️ Điều tra trong Workspace"──┐
Hồ sơ vụ việc ──"🕵️ Mở trong Workspace"───────┤
Chọn trực tiếp (Cảnh báo / Mạng lưới / Tài khoản / Hồ sơ) ─┤
                                              ▼
           Đầu trang: mức, điểm, xác suất ước tính, số mạng con, chỉ báo mạng cao nhất, kiểu mẫu
                                              │   [📁 Mở hồ sơ điều tra từ chủ thể này]
   ┌──────────────┬──────────────┬────────────┼────────────┬──────────────┬───────────────┐
 Tóm tắt bằng   Dòng thời      Truy vết      Mạng lưới    Giải thích AI   Ghi chú điều tra
 chứng (8 mục)  gian           dòng tiền                                  (lưu vào hồ sơ)
```

| Chủ thể | Nguồn | Tài khoản trọng tâm | Giao dịch gắn |
|---|---|---|---|
| 🚨 Cảnh báo | 841 cảnh báo 🔴/🟡 của khung 13/09/2022 09:00–12:00 | người gửi, người nhận | giao dịch cảnh báo |
| 🕸️ Mạng lưới | 10.918 mạng con của Rapid Fund Dispersion Engine (toàn bộ val), xếp theo chỉ báo rủi ro | trung tâm + các tài khoản có vai trò | mọi giao dịch của mạng con |
| 👤 Tài khoản | nhập mã tài khoản | tài khoản đó | — |
| 📁 Hồ sơ | hồ sơ trong phiên (4 luồng PCRT) | tài khoản của hồ sơ | giao dịch của hồ sơ + mạng con đã gắn |

## 3. Sáu thành phần (Task 1–6)

| Tab | Đáp ứng | Chi tiết |
|---|---|---|
| **Tóm tắt bằng chứng** | Task 4 | 8 mục theo `evidence_schema.md`; mỗi mục có danh sách giao dịch căn cứ; tải `.md`; đính kèm vào hồ sơ (có SHA-256) |
| **Dòng thời gian** | Task 1 | Biểu đồ thời gian (trục y = tài khoản, màu = mức rủi ro, kích thước = USD, hình = chiều chuyển); lọc theo tài khoản, khoảng thời gian, mức tối thiểu; bảng gồm số tiền, USD, điểm, mức, mạng con, nguồn dữ liệu |
| **Truy vết dòng tiền** | Task 2 | Chọn tài khoản, hướng (tiền đi đâu / từ đâu), số tầng 1–4, thời gian giữ tiền tối đa. **Nét liền = giao dịch quan sát được**, **nét chấm hồng = dòng tiền SUY LUẬN**; hai bảng tách riêng (xem `fund_flow_tracing.md`) |
| **Mạng lưới** | Task 3 | Plotly: node = tài khoản (màu vai trò, kích thước theo số kết nối, viền trắng = tài khoản trọng tâm), cạnh = giao dịch (màu theo loại mẫu FAN-IN / FAN-OUT / trung gian / chuỗi / gom-tỏa), hình thoi giữa cạnh = giao dịch chọn được. **Zoom, pan** (thanh công cụ), **lọc** (mạng con, chỉ cạnh cảnh báo, USD tối thiểu), **chọn node / cạnh** (bấm hoặc ô chọn), **mở rộng mạng lưới** (+1 bước quanh tài khoản, ±24 giờ, tối đa 200 cạnh), chuyển sang truy vết |
| **Giải thích AI** | Task 5 | Dự đoán (mức), xác suất GBDT thô, điểm hệ thống, xác suất ước tính đã hiệu chỉnh (ghi "≥ 99,5%" ở trần, không ghi 100%); SHAP 10 yếu tố với **tên tiếng Việt kèm tên biến kỹ thuật**; tầm quan trọng toàn cục; ghi rõ SHAP không phải bằng chứng pháp lý |
| **Ghi chú điều tra** | Task 6 | 5 loại (Ghi chú, Nhận định, Bằng chứng đính kèm, Cần xác minh, Kết quả rà soát); cờ cần xác minh và bước xác minh; đính kèm tệp ≤ 5 MB (lưu tên, kích thước, SHA-256); kết quả rà soát (4 lựa chọn); căn cứ = mạng con / giao dịch. Chỉ Cán bộ và Lãnh đạo PCRT được ghi; mọi thao tác vào nhật ký hồ sơ |

## 4. Dữ liệu

| Nguồn | Phạm vi | Dùng cho |
|---|---|---|
| `bundle/data/hi_medium_val_window.parquet` | 233.762 giao dịch, 3 giờ, đủ 28 đặc trưng | cảnh báo, SHAP |
| `inference.edges()` | khung + ngữ cảnh ±24 h quanh 300 cảnh báo cao nhất | dòng thời gian, truy vết |
| `bundle/network/` (mới) | 10.918 mạng con, 122.594 giao dịch, 76.327 liên kết suy luận, trên toàn val HI-Medium | mạng lưới, bằng chứng, dòng tiền suy luận |

Điểm của gói mạng lưới **trùng khớp** với điểm web (95% phân vị GBDT 28 + 5% phân vị DRRE R7, ngưỡng 🟡 của web). 491/841 cảnh báo trong khung có ít nhất một mạng con.

## 5. Hiệu năng

| Bước | Lần đầu (khởi động nguội) | Các lần sau |
|---|---|---|
| Nạp gói mạng lưới + hợp nhất 358.231 giao dịch | ~5 s | cache |
| Chỉ mục truy vết (sắp xếp + tìm nhị phân) | 1,6 s (bản đầu dùng groupby-dict mất 61 s, đã thay) | cache |
| Truy vết 3 tầng | 0,1–0,3 s | |
| Tóm tắt bằng chứng (kèm SHAP lần đầu) | ~7 s | < 1 s |
| Mở trang lần đầu | ~30–40 s trên laptop | vài giây |

## 6. Kiểm thử

`tests/test_investigation.py` có 14 test:
- **Khóa giao dịch:** trùng với định dạng của engine.
- **Dữ liệu hợp nhất:** bao trọn gói mạng lưới, không trùng khóa.
- **Vai trò:** khớp với giao dịch của mạng con.
- **Lọc dòng thời gian:** đúng tài khoản, đúng mức, đúng thứ tự thời gian.
- **Truy vết:** cả hai hướng đúng thứ tự thời gian và đúng giới hạn 72 giờ.
- **Liên kết suy luận:** chỉ nằm giữa các giao dịch đã cho.
- **Tóm tắt bằng chứng:** đủ 8 mục, mọi căn cứ có trong dữ liệu.
- **Xác suất:** không ghi 100%.
- **Ghi chú:** đính kèm, xác minh, kết quả rà soát; chặn ghi chú trống và xác minh lặp lại.
- **Giao diện (Streamlit AppTest):** 4 loại chủ thể chạy không lỗi, đủ 6 tab.

Đã kiểm tra thêm trên trình duyệt: chọn tài khoản, mở rộng mạng lưới, truy vết 3 tầng (114 giao dịch, 44 tài khoản).

## 7. Giới hạn đã biết

- Bấm trực tiếp vào điểm trên biểu đồ phụ thuộc sự kiện chọn của Plotly; ô chọn bên dưới biểu đồ là cách dự phòng luôn dùng được.
- Hồ sơ, ghi chú và tệp đính kèm lưu theo phiên làm việc. Cơ sở dữ liệu thuộc Phase 6.
- Giao dịch ngoài tập validation hoặc ngoài các nguồn trên sẽ không hiển thị.
