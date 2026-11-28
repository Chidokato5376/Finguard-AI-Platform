# Typology-Specific Evaluation — Phase 3, Task 5

*Ground truth: cột `laundering_pattern` (gắn từ `*_Patterns.txt`) và mã vụ (`pattern_id`). Recall đo trên **val-báo-cáo** tại (a) ngưỡng 🟡 chọn trên val-chọn và (b) 1.000 cảnh báo đầu. Nguồn: `typology_<bộ>.csv`. Đây là kết quả trên **nhãn thật**. Chưa dùng kịch bản mô phỏng ở Phase 3; kịch bản mô phỏng sẽ báo cáo riêng ở Phase 8.*

## 1. Hành vi mục tiêu ↔ nhãn có sẵn

| Hành vi trong đặc tả | Ground truth dùng ở đây | Ghi chú |
|---|---|---|
| FAN-IN | Kiểu `FAN-IN` | Nhãn gốc |
| FAN-OUT | Kiểu `FAN-OUT` | Nhãn gốc |
| Rapid transfer / Intermediary account | Kiểu có tài khoản trung gian: `GATHER-SCATTER`, `SCATTER-GATHER`, `STACK`, `CYCLE`, `RANDOM` | Không có nhãn "nhanh"; thời gian giữ tiền ở trung gian từ 1 đến 5 ngày (Phase 1) |
| Multi-layer dispersion | `STACK` (nhiều lớp), `SCATTER-GATHER` | Không có nhãn "số tầng" |
| Không thuộc mẫu nào | `UNSPECIFIED` | 39% số dương của val-báo-cáo HI-Medium |

## 2. HI-Medium — recall theo kiểu (🟡 / top-1000)

| Kiểu | n | M0 | M0s (strict) | **M2s (được chọn)** | M2 (gốc) |
|---|---|---|---|---|---|
| FAN-IN | 187 | 0,91 / 0,55 | 0,86 / 0,38 | 0,87 / 0,36 | — |
| FAN-OUT | 115 | 0,97 / 0,54 | 0,93 / 0,55 | 0,93 / 0,54 | — |
| GATHER-SCATTER | 327 | 0,90 / 0,57 | 0,90 / 0,55 | 0,87 / 0,54 | — |
| SCATTER-GATHER | 283 | 0,95 / 0,68 | 0,93 / 0,64 | 0,93 / 0,63 | — |
| STACK | 240 | 0,95 / 0,67 | 0,90 / 0,55 | 0,92 / 0,62 | — |
| CYCLE | 157 | 0,91 / 0,57 | 0,96 / 0,57 | 0,92 / 0,62 | — |
| RANDOM | 121 | 0,94 / 0,53 | 0,88 / 0,60 | 0,93 / 0,66 | — |
| BIPARTITE | 143 | 0,93 / 0,55 | 0,87 / 0,46 | 0,85 / 0,42 | — |
| **UNSPECIFIED** | **989** | **0,29 / 0,01** | 0,31 / 0,00 | 0,30 / 0,01 | — |

Bảng đầy đủ cho mọi cấu hình nằm trong `typology_hi_medium.csv`.

**Đọc bảng:**
- Với 8 kiểu có mẫu hình mạng lưới, ở mức 🟡 mọi cấu hình đều bắt được **85–97%**. Khác biệt giữa các cấu hình chủ yếu nằm ở top-1000.
- Bỏ rò rỉ thứ tự (M0 → M0s) làm giảm mạnh nhất FAN-IN @1000 (0,55 → 0,38), STACK (0,67 → 0,55) và BIPARTITE (0,55 → 0,46). Đây là các kiểu có nhiều giao dịch dồn cùng phút.
- So với M0s, M2s (thêm FAN-IN/FAN-OUT/Intermediary) cải thiện **STACK** (0,55 → 0,62), **CYCLE** (0,57 → 0,62) và **RANDOM** (0,60 → 0,66), tức là đúng các kiểu có tài khoản trung gian. FAN-IN không cải thiện.
- **UNSPECIFIED vẫn gần như không bắt được ở top-1000 (0–1%) với mọi cấu hình**; ở mức 🟡 chỉ được khoảng 30%. Đây là điểm yếu lớn nhất, và các đặc trưng mạng lưới không giải quyết được.

## 3. HI-Small (412 dương, số mẫu mỗi kiểu nhỏ: 9–59)

| Kiểu | n | M0 | M0s | M1s (được chọn) |
|---|---|---|---|---|
| FAN-IN | 27 | 0,85 / 0,81 | 0,85 / 0,81 | 0,85 / 0,74 |
| FAN-OUT | 23 | 1,00 / 1,00 | 0,96 / 0,91 | 0,96 / 0,91 |
| GATHER-SCATTER | 43 | 0,93 / 0,91 | 0,91 / 0,88 | 0,93 / 0,93 |
| STACK | 59 | 0,86 / 0,85 | 0,90 / 0,80 | 0,93 / 0,78 |
| UNSPECIFIED | 159 | 0,39 / 0,30 | 0,38 / 0,24 | 0,43 / 0,27 |

Số mẫu mỗi kiểu quá nhỏ để rút ra khác biệt có ý nghĩa giữa các cấu hình.

## 4. Đánh giá theo phạm vi vụ (tính độc lập cấp mạng lưới)

Mỗi giao dịch dương được gán vào một trong ba nhóm: (a) thuộc vụ có **toàn bộ** giao dịch nằm trong val; (b) thuộc vụ **trải qua nhiều split**; (c) UNSPECIFIED.

| HI-Medium, val-báo-cáo | n | M0 (🟡 / @1000) | M0s | M2s |
|---|---|---|---|---|
| Vụ trọn trong val | **69** | 0,88 / 0,30 | 0,87 / 0,55 | 0,86 / 0,58 |
| Vụ trải nhiều split | 1.503 | 0,93 / 0,61 | 0,91 / 0,54 | 0,90 / 0,55 |
| UNSPECIFIED | 990 | 0,28 / 0,01 | 0,31 / 0,00 | 0,30 / 0,01 |

- Với các vụ mô hình chưa từng thấy phần nào lúc học, M0 chỉ đưa được 30% lên top-1000, còn bản strict đưa được 55–58%. Đây là gợi ý (n = 69, cần thận trọng) rằng **bản strict khái quát tốt hơn cho mạng lưới mới**, trong khi một phần điểm của M0 đến từ mạng lưới đã gặp ở train cộng với tín hiệu thứ tự.
- HI-Small chỉ có 7 dương thuộc vụ trọn trong val nên không đủ để kết luận.
- Hạn chế: vụ rửa tiền trong AMLWorld kéo dài trung vị 4–9 ngày, dài hơn cả tập val (2,5 ngày ở HI-Medium). Đánh giá độc lập thật sự ở cấp mạng lưới cần split theo vụ, hoặc tập test dài hơn. Việc này đề xuất cho Phase 8.
