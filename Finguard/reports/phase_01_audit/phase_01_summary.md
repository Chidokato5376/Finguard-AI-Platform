# Phase 1 — Tổng kết kiểm toán FinGuard AI (trước FA 2.0)

*28/11/2026 · Nhánh `feat/drre-dot-2` @ `bf5fa77` (+ thay đổi Nghiệp vụ PCRT chưa commit) · Chỉ đọc: không huấn luyện lại, không đổi kiến trúc, không ghi đè file nào. Script đo và số liệu thô nằm trong `evidence/` để chạy lại được.*

## Tệp trong thư mục này

| Tệp | Nội dung |
|---|---|
| `repository_audit.md` | Cấu trúc repo, sơ đồ module, trạng thái từng thành phần, kết quả 402 test |
| `dataset_audit.md` | HI-Small / HI-Medium: kích thước, lược đồ, thiếu, trùng, thời gian, số tiền, định danh, nhãn theo kênh và thời gian, trường dùng được cho RFD |
| `model_audit.md` | GBDT, DRRE R7, SHAP, phân tích mạng lưới, QAPE, checkpoint |
| `feature_audit.csv` | 28 đặc trưng: nhóm A–E, công thức, cửa sổ, trường gốc, xử lý thiếu, tỷ lệ thiếu/giá trị thay thế, rủi ro rò rỉ, liên hệ RFD, tầm quan trọng |
| `label_typology_audit.md` | 4 cấp nhãn, phân bố kiểu hình, đặc điểm từng vụ (thời gian giữ tiền, trung gian, chồng lấn split) |
| `evaluation_audit.md` | Chia tập, rò rỉ, mất cân bằng, chỉ số, ngưỡng, seed, mức kiểm định của từng con số |
| `fa_2_architecture_recommendation.md` | Kiến trúc FA 2.0, phần tái sử dụng, 15 đặc trưng mới, danh sách thay đổi Phase 2 |

## 10 phát hiện chính

1. **Dữ liệu gốc sạch**: 0 giá trị thiếu, 0 timestamp lỗi, 0 số tiền ≤ 0; chỉ 9 (HI-Small) / 20 (HI-Medium) dòng trùng hoàn toàn. **Không có mã giao dịch, số dư, thiết bị, IP.**
2. **Đầu vào khớp tuyệt đối**: train + val + test + đuôi = tổng file gốc, cả số dòng lẫn số nhãn (HI-Medium 31.898.238 dòng / 35.230 nhãn).
3. **Mô hình đang chạy thật là GBDT 28 (95%) + DRRE R7 (5%)**. GBDT tái lập được (lệch 3e-8). SHAP chỉ giải thích GBDT.
4. **Chưa có con số AMLWorld nào được kiểm định độc lập.** Val đã được dùng để chọn cấu hình qua R1–R7, chọn checkpoint DRRE, chọn ngưỡng và hiệu chỉnh. **Tập test HI-Medium còn nguyên.**
5. **Chỉ một seed (42)** cho mọi kết quả AMLWorld.
6. **47% vụ rửa tiền HI-Medium trải qua ≥ 2 split** → đánh giá val chưa độc lập ở cấp mạng lưới.
7. **36% nhãn dương val là UNSPECIFIED** (không thuộc mẫu hình nào) và **GBDT bắt 0% nhóm này** trong 2.000 cảnh báo đầu — đây là nơi bỏ sót lớn nhất, không phải FAN-IN/FAN-OUT.
8. **"Chuyển nhanh" trong AMLWorld không nhanh**: thời gian giữ tiền ở tài khoản trung gian (trung vị) 114 h với GATHER-SCATTER, 48 h với STACK → đặc trưng/engine RFD cần cửa sổ ≥ 7 ngày.
9. **Đặc trưng FAN-IN/FAN-OUT/GATHER-SCATTER (24 h) đã có mã nhưng không cải thiện AUPRC HI-Small trong R1** (KTC 95% chứa 0); mule_chain (+0,051) và cross_bank_fx (+0,039) thì có.
10. **18 đặc trưng gốc phụ thuộc thứ tự dòng trong cùng phút** (khác 10 đặc trưng kịch bản đã xử lý đúng). Rủi ro thấp–trung bình, chưa đo.

Lỗi nhỏ phát hiện thêm: công thức LaTeX trang Quantum hiển thị "orall" (ký tự form-feed ở `prototype/views/quantum.py:31`); `config/config.yaml`, `notebooks/`, `src/qape/benchmark.py` và README còn phản ánh PaySim/IEEE thời vòng 1.

## Bảng tổng hợp

| Component | Current Status | Problem | Recommended Action | Priority |
|---|---|---|---|---|
| Dữ liệu gốc AMLWorld | Sạch, đã đối chiếu khớp | Không có tx ID, số dư, KYC; 9/20 dòng trùng | Ghi rõ giới hạn; thêm bước validate tự động | Trung bình |
| Tiền xử lý & chia tập | Hoàn thiện | Phút biên nằm ở 2 split; docstring "không chồng lấn" chưa chính xác | Ghi chú; tùy chọn cắt theo phút | Thấp |
| 18 đặc trưng gốc | Hoàn thiện, cần nâng cấp | Phụ thuộc thứ tự cùng phút; `amount` trộn tiền tệ | Đo ảnh hưởng; phiên bản `[t−W,t)` + USD | Cao |
| 10 đặc trưng kịch bản (28 cột) | Hoàn thiện | Cửa sổ 24 h ngắn hơn thời gian giữ tiền thật | Thêm cửa sổ 7 ngày cấu hình được | Trung bình |
| 9 mô-đun kịch bản còn lại | Có mã, chưa tích hợp | Không cải thiện ở 24 h | Đo lại với cửa sổ dài; dùng cho Network Engine | Trung bình |
| GBDT 28 | Hoàn thiện (tái lập được) | Không tinh chỉnh; 1 seed | Giữ làm M0; 5 seed | Cao |
| DRRE R7 | Có, cần nâng cấp | Lợi ích nhỏ (+0,018); 1 seed; `git_dirty` | Giữ làm M3 bằng điểm đã chấm; đo seed trên HI-Small | Trung bình |
| Ngưỡng 🔴/🟡 + hiệu chỉnh | Có, cần nâng cấp | Chọn và báo cáo trên cùng val | Tách val-chọn / val-báo cáo; thêm Brier/ECE | **Cao** |
| Đánh giá độc lập | Chưa triển khai | Chưa có số test | Chạy test HI-Medium **một lần** ở Phase 8 (cần đồng ý) | **Cao** |
| Đánh giá cấp mạng lưới | Chưa triển khai | 47% vụ chồng lấn split | Bảng tra vụ; báo cáo "vụ nằm trọn trong val" | Cao |
| Nhóm UNSPECIFIED | Chưa phân tích | 0% recall @2000 | Phân tích lỗi trước khi thêm đặc trưng | Cao |
| SHAP | Hoàn thiện (GBDT) | Không giải thích phần DRRE 5% | Ghi rõ trên giao diện (đã có) | Thấp |
| Phân tích mạng lưới (web) | Có, cần nâng cấp | Chỉ thành phần liên thông; mã cụm không ổn định | Xây Network Engine (Phase 4) | **Cao** |
| QAPE | Có (thử nghiệm) | Chi phí giả định; theo cảnh báo; QAOA chưa có lợi thế | Mô hình chi phí cấu hình được; theo hồ sơ; QAOA ghi là thử nghiệm | Trung bình |
| Quản lý hồ sơ (`cases.py`) | Có mã, chưa commit | Lưu theo phiên; thiếu Reviewer/Admin, DB, test | SQLite + RBAC + máy trạng thái + test A–H (Phase 6) | Cao |
| Kiểm thử | 402/402 đạt | Không có test cho `prototype/` | Thêm test logic hồ sơ, inference | Trung bình |
| Cấu hình, notebooks, README | Lỗi thời | Còn PaySim/IEEE, GraphSAGE | Cập nhật hoặc đánh dấu lưu trữ | Thấp |
| Web — trang Quantum | Lỗi hiển thị | LaTeX "orall" | Sửa 1 ký tự | Thấp |

## Đã đạt tiêu chí nghiệm thu Phase 1?

| Tiêu chí | Kết quả |
|---|---|
| Hiểu toàn bộ kiến trúc mã nguồn | ✅ `repository_audit.md` (sơ đồ đường chạy thực tế) |
| Xác định chính xác dữ liệu và nhãn | ✅ `dataset_audit.md`, `label_typology_audit.md` (đo trên file gốc) |
| Kiểm tra 28 đặc trưng | ✅ `feature_audit.csv` |
| Biết mô hình nào đang hoạt động | ✅ GBDT 28 (95%) + DRRE R7 (5%), tham số đọc từ checkpoint |
| Xác định phần tái sử dụng | ✅ `fa_2_architecture_recommendation.md` §2 |
| Có danh sách thay đổi Phase 2 | ✅ `fa_2_architecture_recommendation.md` §4 |

## Vấn đề chưa giải quyết (cần quyết định trước Phase 2)

1. **Dùng tập test**: chỉ một lần, ở Phase 8, sau khi chốt mọi lựa chọn bằng val — cần chủ dự án đồng ý.
2. **Cập nhật web đã nộp**: hạn nộp vòng 2 (20/11/2026) đã qua; cần kiểm tra quy định BTC trước khi đẩy bản FA 2.0 lên link đã nộp.
3. **Thay đổi Nghiệp vụ PCRT chưa commit**: commit (không đồng tác giả) trước khi Phase 2 sửa thêm mã.
4. **Tài nguyên tính toán**: tính đặc trưng mới trên HI-Medium mất vài giờ; nhiều seed DRRE trên HI-Medium (mỗi lần nhiều giờ) chưa khả thi — đề xuất đo seed trên HI-Small.
5. `ent_n_accounts` (accounts.csv) có rủi ro rò rỉ tương lai — cần quyết định có thử hay không.

Phase 2 **chưa** được bắt đầu.
