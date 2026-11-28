# Label & Typology Audit (Phase 1)

*Số liệu đo trực tiếp trên `*_Trans.csv`, `*_Patterns.txt` và parquet đã xử lý (28/11/2026). Không tạo nhãn mới.*

## 1. Bốn cấp nhãn — có gì, không có gì

| Cấp nhãn | Có sẵn trong AMLWorld? | Nguồn | Ghi chú |
|---|---|---|---|
| **Nhãn giao dịch** | ✅ Có (ground truth gốc) | `Is Laundering` | Toàn bộ 31,9 triệu dòng HI-Medium; đây là nhãn duy nhất mô hình hiện tại học |
| **Nhãn kịch bản (typology)** | ✅ Có cho ~65% nhãn dương | `*_Patterns.txt` → cột `laundering_pattern` | 8 kiểu: FAN-OUT, FAN-IN, GATHER-SCATTER, SCATTER-GATHER, STACK, CYCLE, BIPARTITE, RANDOM. Nhãn dương không thuộc vụ nào → `UNSPECIFIED` |
| **Nhãn mạng lưới (vụ)** | ✅ Có gián tiếp | Mỗi khối `BEGIN … END LAUNDERING ATTEMPT` là một vụ | Chưa được nạp thành mã vụ trong parquet (loader có `pattern_id` nhưng parquet không giữ) |
| **Nhãn tài khoản** | ❌ Không có gốc | — | Chỉ suy ra được ("tài khoản xuất hiện trong ≥ 1 giao dịch rửa tiền") — đó là nhãn **dẫn xuất**, phải ghi rõ khi dùng |

Kiểm tra nhất quán: 0 dòng có `laundering_pattern` mà nhãn âm (mọi dòng trong Patterns đều là rửa tiền).

## 2. Phân bố kiểu hình trong các split

| Kiểu | HI-Medium train | val | test | HI-Small val |
|---|---|---|---|---|
| UNSPECIFIED | 8.681 | **1.983 (36%)** | 1.823 | 299 |
| GATHER-SCATTER | 1.657 | 714 | 562 | 70 |
| SCATTER-GATHER | 2.310 | 617 | 442 | 93 |
| STACK | 2.227 | 540 | 519 | 105 |
| BIPARTITE | 1.372 | 381 | 201 | 35 |
| FAN-IN | 1.257 | 362 | 321 | 44 |
| CYCLE | 1.297 | 345 | 248 | 51 |
| FAN-OUT | 1.301 | 294 | 234 | 41 |
| RANDOM | 975 | 253 | 230 | 22 |
| **Tổng dương** | 21.077 | 5.489 | 4.580 | 760 |

**Phát hiện quan trọng:** 36% nhãn dương của val HI-Medium là UNSPECIFIED, và **GBDT 28 chỉ bắt được 0% nhóm này trong 2.000 cảnh báo đầu** (bảng xếp hạng R7). Mọi kiểu hình có tên đều đạt 48–59%. Nghĩa là phần lớn số vụ bị bỏ sót nằm ở nhóm không có mẫu hình mạng lưới.

## 3. Đặc điểm từng kiểu hình (đo trên từng vụ trong Patterns, HI-Medium)

| Kiểu | Số vụ | GD/vụ (trung vị) | Tài khoản/vụ | TK trung gian* | Kéo dài (giờ, trung vị) | Thời gian giữ tiền ở trung gian (giờ, trung vị) | Vụ trải > 1 split |
|---|---|---|---|---|---|---|---|
| FAN-IN | 355 | 6 | 7 | 0 | 119 | — | 45% |
| FAN-OUT | 345 | 5 | 6 | 0 | 116 | — | 41% |
| GATHER-SCATTER | 322 | 14 | 14,5 | 1 | **227** | **114** | 71% |
| SCATTER-GATHER | 331 | 8 | 6 | 4 | 131 | 73 | 57% |
| STACK | 336 | 10 | 12 | 5 | 103 | 48 | 52% |
| CYCLE | 367 | 5 | 5 | 5 | 122 | 23 | 54% |
| RANDOM | 331 | 4 | 5 | 3 | 94 | 16 | 37% |
| BIPARTITE | 369 | 4 | 8 | 0 | 43 | — | 22% |

\* TK trung gian = tài khoản vừa nhận vừa gửi trong cùng một vụ. HI-Small cho cùng xu hướng (GATHER-SCATTER giữ tiền trung vị 74 h).

**Hệ quả:**
1. Trong AMLWorld, "chuyển tiếp nhanh" **không nhanh**: tiền nằm ở tài khoản trung gian từ 1 đến 5 ngày. Đặc trưng 24 giờ (`mc_forward_ratio_24h`) chỉ phủ được phần ngắn; Phase 2/4 phải dùng cửa sổ cấu hình được tới ≥ 7 ngày.
2. **1.300/2.756 vụ (47%) HI-Medium trải qua nhiều split** (nhiều nhất là train+val: 338 vụ). Đặc trưng vẫn chỉ nhìn quá khứ nên không có rò rỉ thời gian; nhưng cùng một mạng lưới xuất hiện cả lúc học lẫn lúc đánh giá → đánh giá val **không độc lập ở cấp mạng lưới**.

## 4. Nhãn hiện có hỗ trợ nhận diện hành vi nào?

| Hành vi | Ground truth trực tiếp? | Cách đánh giá hợp lệ đề xuất |
|---|---|---|
| FAN-IN | ✅ Kiểu `FAN-IN` (+ pha gom của GATHER-SCATTER, SCATTER-GATHER) | Recall theo kiểu ở cấp giao dịch và cấp vụ; tài khoản trung tâm của vụ = tài khoản nhận nhiều nhất |
| FAN-OUT | ✅ Kiểu `FAN-OUT` (+ pha tỏa của GATHER-SCATTER) | Như trên |
| Rapid transfer | ⚠ Không có nhãn "nhanh"; chỉ có vụ có trung gian (GATHER-SCATTER, STACK, SCATTER-GATHER, CYCLE, RANDOM) | Đánh giá phát hiện **tài khoản trung gian** của các vụ đó; báo cáo phân theo thời gian giữ tiền thực đo, không gọi là "nhanh" nếu > 24 h |
| Intermediary accounts | ⚠ Dẫn xuất: tài khoản vừa nhận vừa gửi trong một vụ | Nhãn dẫn xuất, ghi rõ là suy ra từ Patterns |
| Multi-layer dispersion | ⚠ Gần nhất là `STACK` (nhiều lớp) và `SCATTER-GATHER` | Đánh giá độ sâu đường đi tìm được so với cấu trúc vụ STACK; không có nhãn "số tầng" gốc |
| Nhóm UNSPECIFIED | ❌ Không có cấu trúc | Chỉ đánh giá ở cấp giao dịch |

Nếu cần kịch bản mà dữ liệu không có (ví dụ thay đổi số tầng, thời gian chuyển tiếp), Phase 3/8 phải dùng **mạng lưới mô phỏng có đáp án biết trước**, tách riêng khỏi kết quả trên nhãn thật.

## 5. Đề xuất cho các phase sau

1. Nạp mã vụ (`pattern_id`) vào bảng tra riêng (không ghi đè parquet gốc) để đánh giá cấp mạng lưới.
2. Báo cáo song song: (a) toàn bộ val, (b) chỉ các vụ **nằm trọn** trong val/test (đánh giá mạng lưới độc lập).
3. Không dùng nhãn tài khoản dẫn xuất làm nhãn huấn luyện mà không ghi rõ nguồn gốc.
4. Riêng UNSPECIFIED: phân tích lỗi (kênh, số tiền, lịch sử) trước khi thêm đặc trưng mạng lưới — đặc trưng FAN-IN/FAN-OUT gần như chắc chắn không giúp nhóm này.
