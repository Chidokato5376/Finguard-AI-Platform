# FinGuard AI 2.0 — Giới hạn

Tài liệu này liệt kê **mọi giới hạn đã biết**, kèm bằng chứng và hướng xử lý. FinGuard AI 2.0 là **prototype hỗ trợ cán bộ**, chưa phải hệ thống sẵn sàng vận hành tại ngân hàng.

## 1. Dữ liệu

| Giới hạn | Bằng chứng | Hệ quả |
|---|---|---|
| AMLWorld là dữ liệu giao dịch **mô phỏng** của IBM, không phải ngân hàng thật | Mô tả bộ dữ liệu; Phase 1 | Mọi con số hiệu năng chỉ có giá trị trong bộ sinh này |
| ACH chiếm phần lớn nhãn dương; top cảnh báo gần như toàn ACH | Phase 1, R0 | Mô hình học đặc tính của bộ sinh, chưa chắc khái quát |
| ~39% nhãn dương là UNSPECIFIED (không thuộc mẫu nào trong file Patterns); gần như không bắt được | Phase 3, kiểu hình | Recall thật với nhóm này rất thấp |
| Các ngày «chèn muộn» cuối file gần như toàn rửa tiền (lỗi đã được IBM ghi nhận) | Phase 1–2 | Đã tách thành split `drift`, không dùng để học hay đánh giá |
| Thứ tự dòng trong cùng phút mang tín hiệu nhãn | Phase 2: đảo thứ tự làm đổi 54% dòng dương, AUPRC base18 giảm 0,477 → 0,228 | Mô hình web M0 hưởng lợi từ rò rỉ này; M2s dùng bản strict |
| Không có KYC, số dư, tên, giấy tờ | Lược đồ AMLWorld | Không khẳng định được «tiền vào chính là tiền ra»; trường KYC của STR do cán bộ nhập |
| Đặc trưng tích lũy lệch phân bố theo thời gian (ví dụ tỷ lệ đối tác mới 18,8% → 2,2% từ train sang test) | Phase 1 | Cần học lại định kỳ khi triển khai |

## 2. Mô hình

- **Web đã chuyển từ M0 sang M2s** (29/11/2026). M0 có AUPRC test cao hơn M2s (0,555 so với 0,523) nhờ rò rỉ thứ tự dòng cùng phút, nhưng với 71 vụ hoàn toàn mới chỉ phát hiện 85,9% so với 91,5% của M2s. Trên AMLWorld, các con số «đẹp» của web vì vậy thấp hơn trước; đó là cái giá của việc bỏ tín hiệu không tồn tại khi chạy thật.
- **DRRE R7:**
  - kém GBDT (AUPRC val 0,42 so với 0,59);
  - học trên cột có rò rỉ;
  - chỉ một lần huấn luyện (~20 giờ).

  Phần đóng góp khi trộn nhỏ, +0,018 [+0,010; +0,027] trên nửa sau val. DRRE là hướng **nghiên cứu**, không phải thành phần chính.
- **Ngưỡng 🔴 / 🟡** chọn trên val-chọn và **lệch theo thời gian**. Trên test, mức 🟡 nhắm recall 70% chỉ đạt **64,5%**, và precision 🔴 dao động 69–76% giữa các seed. Cần hiệu chỉnh ngưỡng định kỳ.
- **Kết quả test** (một lần, 5 seed): M2s AUPRC 0,523 ± 0,005. Trên tập test, UNSPECIFIED chiếm 40% giao dịch dương nhưng recall chỉ 27%. Xem `FA_2.0_Model_Evaluation.md`.
- **Lệch phân bố:** trên dữ liệu **mô phỏng** của phép thử đầu-cuối, mô hình học trên AMLWorld cảnh báo 19% giao dịch nền (so với 0,3% trên AMLWorld). Đây là dấu hiệu mô hình **nhạy với lệch phân bố**: tài khoản mới, ít lịch sử. Triển khai trên dữ liệu ngân hàng thật bắt buộc phải học lại và hiệu chỉnh lại ngưỡng.

## 3. Engine mạng lưới (Rapid Fund Dispersion)

Đo trên dữ liệu **MÔ PHỎNG**, 10 lần lặp mỗi giá trị (`reports/phase_08_validation/robustness_simulated_summary.csv`). Giả lập mô hình cảnh báo đúng một giao dịch của mẫu.

| Tham số | Phát hiện được | Không phát hiện / một phần | Nguyên nhân |
|---|---|---|---|
| Số tài khoản nguồn (FAN-IN) | ≥ 5: 100% | 2–4: 0% | `min_partners: 5` |
| Số tài khoản đích (FAN-OUT) | ≥ 5: 100% | 2–4: 0% | `min_partners: 5` |
| Thời gian giữ tiền ở trung gian (gom-tỏa) | ≤ 48 giờ: 100% | ≥ 72 giờ: 0% | `max_gap_hours: 72` |
| Độ phân tán thời gian của pha tỏa | ≤ 72 giờ: 100% | 120 giờ: 70%; 168 giờ: 20% | cửa sổ 72 giờ |
| Số tầng trung gian (chuỗi nhiều nhánh) | 2 tầng: 40% đủ ≥ 50% cạnh | 3–6 tầng: 10–20%; phủ trung bình 13–20% số cạnh; tới đích cuối ≤ 40% | xem dưới |

**Chuỗi nhiều tầng có nhiều đường đi chỉ được dựng lại một phần.** Mỗi khoản chuyển ra được nối với **khoản nhận vào gần nhất trước nó** (`relay_links`). Khi một tài khoản nhận từ hai nguồn rồi chuyển đi, nhánh đến sớm hơn bị cắt khỏi chuỗi; giới hạn `max_depth: 4` cũng chặn chuỗi dài.

**Đề xuất (chưa làm, vì sẽ thay đổi toàn bộ kết quả Phase 4):** nối mỗi khoản ra với mọi khoản vào trong cửa sổ giữ tiền, có khớp số tiền, rồi đánh giá lại trên val.

Ngoài ra:
- **Chỉ báo rủi ro mạng lưới** là chỉ báo xếp hạng (noisy-OR trên điểm đã hiệu chỉnh), **không phải xác suất**.
- **Chế độ thuần cấu trúc** (không neo vào cảnh báo) sinh hàng chục nghìn mạng con, và FAN-OUT / RELAY kém ngẫu nhiên. Vì vậy engine mặc định neo vào giao dịch bị cảnh báo; mẫu không có giao dịch nào bị mô hình cảnh báo sẽ không hiện.

## 4. Quản lý hồ sơ & báo cáo

- **Đăng nhập demo** không mật khẩu. Cần SSO / LDAP khi triển khai; RBAC ở tầng xử lý giữ nguyên.
- **SQLite** phù hợp prototype. Cần PostgreSQL và kho nhật ký chỉ ghi thêm bên ngoài (WORM / SIEM, chuỗi băm).
- **«Đặt lại dữ liệu minh họa»** xóa cả nhật ký, chỉ dành cho demo.
- **Cấu trúc STR 11 nhóm** là cấu trúc nội bộ của đặc tả FA 2.0, **không phải mẫu biểu chính thức của NHNN**.
  - Không có kênh nộp thật; «Đã nộp» là mô phỏng.
  - Khi triển khai cần đối chiếu văn bản hiện hành (Luật Phòng, chống rửa tiền 14/2022/QH15 và hướng dẫn), có ký số.
- **Hạn xử lý theo nguồn** là tham số cấu hình, không phải quy định pháp lý.

## 5. Phân bổ nguồn lực (QAPE)

- Giờ ước tính, hệ số phức tạp, quỹ giờ và hệ số «đang xử lý» đều là **giả định**. Cần hiệu chỉnh bằng dữ liệu thời gian xử lý thật.
- Chưa xét kỹ năng chuyên môn, xung đột lợi ích hay địa bàn của cán bộ.
- **QAOA không có lợi thế** so với ILP / greedy. Chỉ chạy lô ≤ 6 hồ sơ trên mô phỏng statevector, chậm hơn ILP khoảng 100 lần. Đây là thử nghiệm; **không khẳng định lợi thế lượng tử**.

## 6. Kiểm định

- **Tập test** cùng bộ sinh với train / val. Đây là đánh giá độc lập **trong** AMLWorld, không phải trên dữ liệu thật. Đề xuất đánh giá thêm:
  - HI-Large hoặc LI-Medium (cùng bộ sinh, tham số khác);
  - dữ liệu ngân hàng ẩn danh (nếu có).
- **Phép thử đầu-cuối và độ bền** dùng dữ liệu **mô phỏng**. Chúng kiểm tra các bước nối với nhau và phạm vi phát hiện của engine, không đo chất lượng phát hiện thật.
- **Hiệu năng** đo trên một laptop. Số liệu khác nhau đáng kể giữa cắm sạc và chạy pin.
