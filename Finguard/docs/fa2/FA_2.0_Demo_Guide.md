# FinGuard AI 2.0 — Hướng dẫn demo

> **Ghi nhãn dữ liệu:**
> - Giao dịch trên web là **AMLWorld HI-Medium của IBM**: dữ liệu ngân hàng **mô phỏng** có nhãn, không phải khách hàng thật.
> - Hồ sơ minh họa (CASE-00001…00011) và người dùng demo là **dữ liệu demo**.
> - Phiên bản tổng hợp của kịch bản A, B (`src/simulation/patterns.py`) là **dữ liệu MÔ PHỎNG (synthetic)**; tài khoản mang tiền tố `SIM`.

## 0. Chuẩn bị

1. Chạy web: `streamlit run Finguard/prototype/app.py`. Trên Streamlit Cloud thì mở link prototype.
2. Muốn có đủ hồ sơ minh họa của Phase 7 (CASE-00005 đang lập STR, hàng đợi CASE-00006…00011):
   - đăng nhập **Quản trị hệ thống** → **Quản trị & nhật ký** → «Đặt lại dữ liệu minh họa»;
   - gõ `ĐẶT LẠI` để xác nhận.
3. Đổi người dùng ở **thanh bên** («Đăng nhập (demo)»). Mỗi bước dưới đây ghi rõ người dùng cần chọn.

## Kịch bản A — Gom rồi tỏa qua tài khoản trung gian

*Nhiều tài khoản chuyển vào một tài khoản trung gian, sau đó tài khoản này chuyển tiền tới nhiều tài khoản đích.*

**Dữ liệu:** mạng con **`GS-A8AC9F5977`** (GATHER_SCATTER) trong gói web, AMLWorld mô phỏng của IBM.
- 6 nguồn → `B00741_800562A30` → 7 đích;
- 25 giao dịch, 5 giao dịch bị mô hình cảnh báo;
- chỉ báo rủi ro mạng lưới 1,00 (chỉ báo, không phải xác suất).

| # | Người dùng | Trang | Thao tác | Điểm cần chỉ ra |
|---|---|---|---|---|
| 1 | Trưởng phòng | Investigation Workspace | «Chủ thể điều tra» = 🕸️ Mạng lưới; «Loại mẫu» chỉ giữ gom-rồi-tỏa; chọn `GS-A8AC9F5977` | Sơ đồ vai trò nguồn → trung gian → đích; dòng tiền **quan sát được** tách với **suy luận** |
| 2 | Trưởng phòng | Investigation Workspace | Xem các tab Tóm tắt bằng chứng, Dòng thời gian, Mạng lưới, Giải thích AI | Vì sao bị cảnh báo; giới hạn «không có số dư» |
| 3 | Trưởng phòng | Investigation Workspace | «📁 Mở hồ sơ điều tra từ chủ thể này» | Hồ sơ `INTERNAL_DETECTION`, gắn mạng con, giao dịch, tài khoản |
| 4 | Trưởng phòng | Phân bổ hồ sơ (QAPE) | Chạy so sánh, áp dụng phương án ILP | Đề xuất có cân tải; lãnh đạo bấm mới thành phân công |
| 5 | Cán bộ được giao | Hồ sơ vụ việc | Bắt đầu điều tra, ghi nhận định, đính kèm tệp (SHA-256), kết luận STR, trình rà soát | Chỉ người được giao mới làm được |
| 6 | Cán bộ rà soát → Trưởng phòng | Hồ sơ vụ việc | Rà soát đạt → Phê duyệt | Người kết luận không tự rà soát được |

## Kịch bản B — Chuỗi nhiều tầng, chuyển tiếp nhanh, nhiều đường đi

**Dữ liệu:** mạng con **`CH-47ABE039E4`** (CHAIN): 7 tầng, 14 tài khoản, 33 giao dịch, 5 giao dịch bị cảnh báo. Có thể thay bằng `CH-8478C7F95B` (7 tầng, 29 tài khoản, 63 giao dịch). Mã mạng con là mã ổn định theo giao dịch; chúng đổi khi tập cảnh báo neo đổi, như khi web chuyển sang M2s.

| # | Người dùng | Trang | Thao tác | Điểm cần chỉ ra |
|---|---|---|---|---|
| 1 | Trưởng phòng (hoặc cán bộ đã được giao hồ sơ) | Investigation Workspace | 🕸️ Mạng lưới, «Loại mẫu» = chuỗi nhiều tầng, chọn `CH-47ABE039E4`; tab «Truy vết dòng tiền»: hướng forward / backward, «Số tầng» 3 | Thời gian giữ tiền giữa các tầng; đường đi nhiều nhánh |
| 2 | (như trên) | Investigation Workspace | Tab «Mạng lưới»: lọc «Mức tối thiểu», chọn nút → «➕ Mở rộng mạng lưới quanh tài khoản này» | Tương tác chọn / lọc / mở rộng |
| 3 | — | — | Đi tiếp như kịch bản A, bước 3–6 | |
| 4 | Cán bộ được giao | Báo cáo STR | Sau khi hồ sơ được duyệt: «Bắt đầu lập STR» → tạo bản nháp | 11 nhóm; trường KYC hiện **«⚠ CHƯA ĐẦY ĐỦ»** — hệ thống không tự điền |

**Giới hạn cần nói khi demo** (đo ở Phase 8, dữ liệu mô phỏng): engine dựng lại **một phần** chuỗi nhiều nhánh. Mỗi khoản ra chỉ nối với khoản vào gần nhất trước nó. Xem `FA_2.0_Limitations.md`.

## Kịch bản C — Yêu cầu từ cơ quan bên ngoài, điều tra và trình phê duyệt

**Dữ liệu:** hồ sơ minh họa **CASE-00003**.
- Nguồn `EXTERNAL_REQUEST`, văn bản «MH-01/2026 (minh họa)», Cơ quan Cảnh sát điều tra (minh họa);
- 3 tài khoản, trạng thái «Chờ bổ sung thông tin», giao cho Cán bộ điều tra 02.

| # | Người dùng | Trang | Thao tác |
|---|---|---|---|
| 1 | Trưởng phòng | Tiếp nhận hồ sơ | (Tùy chọn) Cho xem biểu mẫu nguồn «Yêu cầu từ cơ quan nhà nước»: số văn bản, hạn theo văn bản |
| 2 | Cán bộ điều tra 02 | Hồ sơ vụ việc → CASE-00003 | «Đã nhận đủ thông tin» → ghi chú, đính kèm → «Hoàn tất điều tra» (kết luận STR, kết quả) → «Trình rà soát» |
| 3 | Cán bộ rà soát | Hồ sơ vụ việc | «Rà soát đạt — trình phê duyệt» (lý do) |
| 4 | Trưởng phòng | Hồ sơ vụ việc | «Phê duyệt» (lý do) |
| 5 | Cán bộ điều tra 02 | Báo cáo STR | «Bắt đầu lập STR» → tạo bản nháp → điền KYC **minh họa** → lưu (v2) → trình rà soát |
| 6 | Cán bộ rà soát → Trưởng phòng | Báo cáo STR | Rà soát đạt → Phê duyệt → Chốt bản → **Nộp (MÔ PHỎNG)** |
| 7 | Trưởng phòng | Báo cáo STR → Xuất file | Tạo gói ZIP; mở `manifest.json` cho thấy Case ID và SHA-256 |
| 8 | Quản trị | Quản trị & nhật ký | Lọc nhật ký theo CASE-00003: toàn bộ chuỗi thao tác, người, lý do |

**Phương án nhanh:** CASE-00005 đã ở «Đang lập STR» và có sẵn bản nháp `STR-00005-01`. Bắt đầu từ bước 5.

## Phiên bản tổng hợp (dữ liệu MÔ PHỎNG)

```bash
python -X utf8 scripts/phase8_e2e.py          # nền + A + B tổng hợp → 14 bước đầu-cuối, ghi e2e_run.json
python -X utf8 scripts/phase8_robustness.py   # độ bền engine theo số nguồn / đích / thời gian / số tầng / phân tán
```

Kết quả nằm ở `reports/phase_08_validation/`. Mọi dòng có `simulated = True`.

## Câu hỏi thường gặp khi demo

- **«Hệ thống có tự gửi STR không?»** Không. Không có kết nối mạng tới NHNN; «Đã nộp» là trạng thái mô phỏng.
- **«AI có tự phê duyệt không?»** Không. Vai trò hệ thống không có bước nào sau khi tạo hồ sơ (có test).
- **«Con số hiệu năng mô hình lấy ở đâu?»** Từ `FA_2.0_Model_Evaluation.md`: test HI-Medium chạy một lần theo giao thức đăng ký trước, 5 seed.
