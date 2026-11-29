# QAPE Case Allocation — FA 2.0 Phase 7 (Tasks 4, 5)

*Mã: `src/qape/case_allocation.py` (dùng lại `src/qape/qubo.py`, `solvers.py`) · cấu hình: `config/fa2_qape_cases.yaml` · benchmark: `scripts/phase7_qape_cases.py` → [`resource_optimization_benchmark.csv`](resource_optimization_benchmark.csv), [`resource_optimization_summary.csv`](resource_optimization_summary.csv) · giao diện: trang **Phân bổ hồ sơ (QAPE)**.*

## 1. Từ cảnh báo sang hồ sơ

| | QAPE cũ (Phase 0–6) | QAPE theo hồ sơ (Phase 7) |
|---|---|---|
| Đơn vị | Cảnh báo trong một ca | Hồ sơ chưa phân công (Mới / Đánh giá ban đầu) |
| Quyết định | Chọn cảnh báo nào xem (1 ba lô) | Giao hồ sơ nào cho **cán bộ nào** (nhiều ba lô) |
| Chi phí | Phút xử lý giả định | Giờ ước tính theo nguồn, quy mô, độ phức tạp |
| Bắt buộc | r ≥ 90 | Theo cấu hình: mức Khẩn, sắp đến hạn, (tùy chọn) theo nguồn |
| Kết quả | Hàng đợi ca | **Đề xuất** phân công; lãnh đạo bấm áp dụng, hệ thống ghi nhật ký với tên lãnh đạo |

Trang QAPE cũ theo cảnh báo (**Quantum Optimization**) giữ nguyên. Lớp `Alert` có thêm trường tùy chọn `mandatory`: nếu để trống thì giữ quy tắc r ≥ 90 như trước (có test tương thích).

## 2. Bài toán

```
max  Σ_c Σ_k  r_c · u_c · x_ck
s.t. Σ_k x_ck ≤ 1                         ∀c   (mỗi hồ sơ tối đa một cán bộ)
     Σ_c h_c · x_ck ≤ R_k                 ∀k   (quỹ giờ còn lại của cán bộ)
     Σ_k x_ck = 1                         ∀c bắt buộc
```

| Yếu tố của đặc tả | Ký hiệu | Cách tính (cấu hình) |
|---|---|---|
| Case risk priority | r_c | Khẩn 95 · Cao 75 · Trung bình 50 · Thấp 25 |
| Deadline / SLA | u_c | 1 + 1,0 · clip((10 − ngày làm việc còn lại) / 10, 0, 1); quá hạn 2,5; không có hạn 1,0 |
| Estimated investigation time | h_c | (giờ cơ bản theo nguồn + 0,5·TK + 0,1·GD + 0,25·cảnh báo) × hệ số phức tạp, làm tròn 0,5 giờ, trần 24 |
| Case complexity | — | điểm = TK + 0,2·GD + 2·(có mạng con / cảnh báo) + 2·(yêu cầu cơ quan): Đơn giản ×1,0 · Trung bình (≥4) ×1,3 · Phức tạp (≥9) ×1,7 |
| Investigator capacity | R_k | 5 ngày × 6 giờ − 50% giờ ước tính của hồ sơ đang xử lý; sửa được trên trang |
| Mandatory priority constraints | — | mức Khẩn, hoặc còn ≤ 1 ngày làm việc (kể cả quá hạn) |

**Không tự đặt SLA thực tế:** mọi con số trên là tham số giả định trong `config/fa2_qape_cases.yaml`. Hạn xử lý của hồ sơ lấy từ Phase 6 (cấu hình theo nguồn, hoặc theo văn bản với yêu cầu cơ quan nhà nước).

## 3. Sáu phương pháp

| Phương pháp | Cách làm | Ghi chú |
|---|---|---|
| FIFO / FCFS | Theo thứ tự nhận, giao cho người còn nhiều giờ nhất | Không biết ưu tiên, có thể bỏ sót hồ sơ bắt buộc |
| Ưu tiên (heuristic) | Bắt buộc → điểm ưu tiên → hạn gần → nhận sớm | Cách làm phổ biến của bộ phận nghiệp vụ |
| Greedy | Bắt buộc → giá trị / giờ giảm dần, xếp best-fit | |
| ILP (PuLP / CBC) | Giải trực tiếp bài toán trên, khởi động ấm từ greedy, giới hạn 20 s | Nếu hồ sơ bắt buộc vượt quỹ giờ: trả `infeasible` và nghiệm nới lỏng (bỏ ít hồ sơ bắt buộc nhất), yêu cầu lãnh đạo bổ sung nguồn lực |
| QUBO-SA (dwave-neal) | **Dùng lại** `build_quadratic_program` / `solve_simulated_annealing`: bước 1 chọn hồ sơ trên QUBO với ngân sách = tổng quỹ giờ; bước 2 xếp best-fit | Phân rã 2 bước nới lỏng quỹ từng người, nên có thể có hồ sơ được chọn nhưng không vừa ai |
| QAOA (Qiskit, mô phỏng statevector) | Như QUBO-SA, bộ giải `solve_qaoa` | **Thử nghiệm**, chỉ chạy lô ≤ 6 hồ sơ (≤ 16 qubit gồm biến slack) |

Sau khi giải, ILP còn chạy bước **cân tải** (`rebalance`): giữ nguyên tập hồ sơ được chọn (nên giá trị mục tiêu không đổi) rồi xếp lại, hồ sơ lớn trước, cho người còn nhiều giờ nhất. Bước này tránh trường hợp có nhiều nghiệm tối ưu ngang nhau mà nghiệm được chọn lại lệch tải; nó được phát hiện khi chạy thử trên web (9 so với 21,5 giờ, sau khi sửa còn 17,0 so với 13,5 giờ).

Ngoài ra còn tính **cận trên LP** (nới lỏng tuyến tính). Cận này cho phép đo độ tối ưu của mọi phương pháp kể cả khi ILP dừng ở giới hạn thời gian.

## 4. Benchmark (Task 5)

**Thiết lập:**
- **30 lô MÔ PHỎNG:** 5 quy mô (6 hồ sơ / 2 cán bộ, 20/3, 50/5, 100/8, 200/12) × 2 mức thiếu người (tổng giờ / tổng quỹ = 1,2 và 1,6) × 3 seed.
- **156 lần giải:** 5 phương pháp trên mọi lô, cộng QAOA trên 6 lô nhỏ nhất.
- **Lô sinh ngẫu nhiên** theo giả định (`synthetic_batch`). Đây không phải số liệu ngân hàng; kết quả chỉ để so sánh bộ giải.
- **Máy:** laptop của nhóm, cắm sạc, chạy một tiến trình.
- **Lệnh:** `python -X utf8 scripts/phase7_qape_cases.py`.

### 4.1 Tổng hợp 30 lô

| Phương pháp | Giá trị / cận LP (TB) | Hồ sơ rủi ro cao được giao | Hồ sơ bắt buộc bị bỏ sót | Vượt quỹ giờ | Lô thỏa mọi ràng buộc |
|---|---|---|---|---|---|
| FIFO / FCFS | 0,852 | 698 / 920 (75,9%) | **162** | 0 | 7 / 30 |
| Ưu tiên (heuristic) | 0,954 | **918 / 920 (99,8%)** | 0 | 0 | 30 / 30 |
| Greedy | 0,974 | 865 / 920 (94,0%) | 0 | 0 | 30 / 30 |
| **ILP (PuLP/CBC)** | **0,984** | 866 / 920 (94,1%) | 0 | 0 | 30 / 30 |
| QUBO-SA | 0,885 | 777 / 920 (84,5%) | 0 | 0 | 30 / 30 |
| QAOA (6 lô nhỏ) | 0,896 | 10 / 12 | 0 | 0 | 6 / 6 |

### 4.2 Theo quy mô (trung bình 6 lô)

| Hồ sơ | Phương pháp | Hồ sơ được giao | Giờ giao | Giá trị / ILP | Thời gian (s) | ILP chứng minh tối ưu |
|---|---|---|---|---|---|---|
| 6 | FIFO · Ưu tiên · Greedy | 4,0 · 4,0 · 4,3 | 20,9 · 21,8 · 24,0 | 0,936 · 0,944 · 0,978 | < 0,001 | |
| 6 | ILP | 4,5 | 25,0 | 1,000 | 0,03 | 6 / 6 |
| 6 | QUBO-SA · QAOA | 4,0 · 4,2 | 24,4 · 25,4 | 0,927 · 0,942 | 0,08 · **3,10** | |
| 20 | FIFO · Ưu tiên · Greedy · ILP · QUBO-SA | 15,3 · 15,2 · 15,5 · 15,8 · 14,3 | | 0,880 · 0,975 · 0,983 · 1 · 0,920 | ILP 4,9; còn lại ≤ 0,1 | 5 / 6 |
| 50 | (cùng thứ tự) | 36,5 · 37,5 · 40,2 · 40,5 · 34,7 | | 0,833 · 0,974 · 0,992 · 1 · 0,899 | ILP 13,5; QUBO-SA 0,39 | 2 / 6 |
| 100 | | 76,3 · 79,2 · 83,8 · 84,0 · 70,8 | | 0,841 · 0,982 · 0,997 · 1 · 0,882 | ILP 20,2 (giới hạn); QUBO-SA 1,2 | 0 / 6 |
| 200 | | 150,2 · 149,8 · 161,7 · 161,7 · 135,2 | | 0,844 · 0,972 · 1,000 · 1 · 0,876 | ILP 20,2 (giới hạn); QUBO-SA 4,3 | 0 / 6 |

Chi tiết từng lần chạy: [`resource_optimization_benchmark.csv`](resource_optimization_benchmark.csv). Tổng hợp theo quy mô: [`resource_optimization_summary.csv`](resource_optimization_summary.csv).

### 4.3 Nhận xét

1. **FIFO không dùng được khi thiếu người.** FIFO bỏ sót 162 hồ sơ bắt buộc trong 30 lô (16,8 hồ sơ mỗi lô ở quy mô 200) và chỉ giao 76% hồ sơ rủi ro cao. Đây là lý do cần một lớp phân bổ.
2. **ILP tốt nhất theo hàm mục tiêu**, đạt trung bình 98,4% cận LP; cận LP là cận lỏng nên khoảng cách thật còn nhỏ hơn.
   - ILP chứng minh tối ưu ở lô ≤ 20 hồ sơ (11/12 lô) và 2/6 lô 50 hồ sơ.
   - Từ 100 hồ sơ, CBC dừng ở giới hạn 20 s do bài toán nhiều ba lô có nhiều nghiệm đối xứng.
   - Ở 200 hồ sơ, CBC không vượt được nghiệm khởi động. Cả 6 lô giữ nghiệm greedy, và việc này được ghi rõ trong cột `note`.
3. **Greedy rất sát tối ưu và gần như tức thời:** đạt 97–100% ILP, chạy dưới 1 ms. Ở quy mô lớn đây là lựa chọn thực dụng.
4. **Đánh đổi giữa hai cách xếp ưu tiên.** Heuristic ưu tiên giao 99,8% hồ sơ rủi ro cao nhưng xử lý ít hồ sơ hơn (tổng giá trị thấp hơn 2–3%). ILP và greedy tối đa tổng giá trị r·u, nên đôi khi đổi một hồ sơ «Cao» tốn giờ lấy vài hồ sơ nhỏ hơn. Muốn ưu tiên tuyệt đối rủi ro cao thì tăng chênh lệch trong `priority_score` hoặc đưa mức «Cao» vào `mandatory.priorities`. Đây là lựa chọn chính sách của lãnh đạo, không phải của thuật toán.
5. **QUBO-SA và QAOA không có lợi thế.**
   - QUBO-SA kém greedy khoảng 5–12 điểm phần trăm (so với ILP). Nguyên nhân là phân rã hai bước (nới lỏng quỹ từng người) và hàm phạt mềm.
   - QAOA chỉ chạy được lô 6 hồ sơ trên mô phỏng, chậm hơn ILP khoảng 100 lần (3,1 s so với 0,03 s) và kém hơn (0,942 so với 1,000 ILP).
   - Theo đúng đặc tả, QAOA **chỉ được trình bày như phương án thử nghiệm**; không có bằng chứng lợi thế thực tế.
6. **Mọi phương pháp trừ FIFO** đều thỏa toàn bộ ràng buộc ở cả 30 lô: không vượt quỹ giờ, không bỏ sót hồ sơ bắt buộc.

**Khuyến nghị mặc định trên trang:**
- ILP cho hàng đợi thực tế (thường vài chục hồ sơ, giải tối ưu dưới vài giây).
- Greedy cho lô rất lớn.
- Luôn hiển thị cột «So với cận LP» để lãnh đạo thấy độ tối ưu.

## 5. Trên web

Trang **Phân bổ hồ sơ (QAPE)** dành cho Lãnh đạo và Rà soát.
- **Nguồn dữ liệu:** chọn «Hàng đợi thật» (hồ sơ Mới / Đánh giá ban đầu trong CSDL; quỹ giờ trừ hồ sơ đang xử lý, sửa được) hoặc «Lô MÔ PHỎNG».
- **So sánh:** chạy so sánh, xem bảng chỉ số, biểu đồ giá trị và phương án của từng phương pháp.
- **Áp dụng (chỉ Lãnh đạo):** khi bấm «Phân công», hệ thống gọi `CaseService.act` «Bắt đầu đánh giá ban đầu» (nếu hồ sơ đang Mới) rồi «Phân công».
  - Nhật ký ghi tên lãnh đạo và lý do «Theo đề xuất QAPE (…)».
  - RBAC và quy tắc trạng thái của Phase 6 vẫn áp dụng.

## 6. Giới hạn

- Giờ ước tính, hệ số phức tạp, quỹ giờ và hệ số «đang xử lý» là giả định. Cần hiệu chỉnh bằng dữ liệu thời gian xử lý hồ sơ thật trước khi dùng cho quyết định.
- Mô hình chưa xét kỹ năng chuyên môn, xung đột lợi ích hay địa bàn của cán bộ. Có thể thêm ràng buộc vào ILP khi có dữ liệu.
- Mô hình phân bổ một kỳ, không lập lịch theo ngày.
- Benchmark trên lô mô phỏng. Hàng đợi thật của demo chỉ có 6–7 hồ sơ chưa phân công.
