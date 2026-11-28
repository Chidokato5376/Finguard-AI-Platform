# Ablation Study — Phase 3, Task 4

*Mỗi dòng là một GBDT cấu hình M0, học trên train, cùng split. Con số chính là AUPRC **val-báo-cáo** (nửa sau val). Cột "bắt @1000" = số giao dịch rửa tiền trong 1.000 cảnh báo đầu của val-báo-cáo. Nguồn: `ablation_<bộ>.csv`, `phase3_<bộ>.json` (KTC 95% bootstrap ghép cặp 100 vòng trên val-báo-cáo).*

## 1. HI-Medium (2.562 dương trên val-báo-cáo)

| Mô hình | Cột | Bản gốc: AUPRC chọn / **báo cáo** / bắt @1000 | Bản strict: AUPRC chọn / **báo cáo** / bắt @1000 |
|---|---|---|---|
| 18 cột gốc | 18 | 0,536 / **0,501** / 885 | 0,367 / **0,342** / 629 |
| + 10 kịch bản (= M0) | 28 | 0,612 / **0,575** / 944 | 0,558 / **0,526** / 859 |
| M0 + FAN-IN (5) | 33 | 0,616 / **0,596** / 946 | 0,556 / **0,516** / 852 |
| M0 + FAN-OUT (6) | 34 | 0,619 / **0,588** / 945 | 0,561 / **0,518** / 857 |
| M0 + Rapid transfer (6) | 34 | 0,626 / **0,596** / 959 | 0,547 / **0,519** / 867 |
| M0 + Intermediary (3) | 31 | 0,627 / **0,598** / 946 | 0,551 / **0,521** / 868 |
| M0 + FAN-IN + FAN-OUT + Intermediary (= M2) | 42 | 0,632 / **0,601** / 950 | 0,571 / **0,537** / 875 |
| M0 + toàn bộ RFD 20 | 48 | 0,623 / **0,604** / 960 | 0,572 / **0,539** / 876 |
| DRRE R7 riêng | 28 | 0,447 / **0,395** / 677 | — |

Δ AUPRC val-báo-cáo [KTC 95%]:

| So sánh | Bản gốc | Bản strict |
|---|---|---|
| M1 (+Rapid transfer) vs M0 | **+0,022 [+0,012; +0,030]** | −0,006 [−0,015; +0,003] |
| M2 (+Graph 14 cột) vs M0 | **+0,026 [+0,016; +0,036]** | **+0,011 [+0,003; +0,020]** |
| M3 (⊕ DRRE) vs M0 | **+0,019 [+0,010; +0,027]** | +0,021 [+0,013; +0,026] ⚠ |
| M4 (+RFD 20 ⊕ DRRE) vs M0 | **+0,029 [+0,018; +0,040]** | +0,024 [+0,016; +0,031] ⚠ |
| Strict vs gốc (M0s vs M0) | **−0,049 [−0,063; −0,035]** | |

⚠ M3s/M4s trộn điểm DRRE R7, mà DRRE R7 học trên đủ 14 cột gốc phụ thuộc thứ tự → không thật sự strict (xem `final_model_selection.md`).

## 2. HI-Small (412 dương trên val-báo-cáo)

| Mô hình | Cột | Bản gốc: chọn / **báo cáo** / bắt @1000 | Bản strict: chọn / **báo cáo** / bắt @1000 |
|---|---|---|---|
| 18 cột gốc | 18 | 0,469 / **0,478** / 253 | 0,252 / **0,231** / 184 |
| M0 | 28 | 0,567 / **0,580** / 277 | 0,453 / **0,495** / 259 |
| M0 + FAN-IN | 33 | 0,551 / **0,574** / 274 | 0,458 / **0,480** / 264 |
| M0 + FAN-OUT | 34 | 0,567 / **0,557** / 252 | 0,456 / **0,455** / 244 |
| M0 + Rapid transfer | 34 | 0,570 / **0,562** / 258 | 0,461 / **0,484** / 255 |
| M0 + Intermediary | 31 | 0,568 / **0,572** / 268 | 0,464 / **0,504** / 260 |
| M2 | 42 | 0,552 / **0,552** / 249 | 0,461 / **0,489** / 255 |
| M0 + RFD 20 | 48 | 0,547 / **0,537** / 245 | 0,466 / **0,475** / 243 |
| DRRE R5 riêng | 28 | 0,325 / **0,381** / 224 | — |

Trên HI-Small, không phần bổ sung nào cải thiện M0 một cách có ý nghĩa thống kê. M2 và M4 bản gốc còn **kém hơn** M0: M2 −0,028 [−0,052; −0,002], M4 −0,034 [−0,055; −0,007].

## 3. Thành phần nào thực sự mang lại giá trị

| Thành phần | HI-Medium | HI-Small | Kết luận |
|---|---|---|---|
| 18 đặc trưng gốc | Nền tảng; **một nửa tín hiệu đến từ thứ tự dòng cùng phút** (bản strict: 0,501 → 0,342) | 0,478 → 0,231 | Giữ, nhưng chỉ dùng bản strict cho dữ liệu thật |
| 10 cột kịch bản (mule_chain, cross_bank_fx, cycle) | +0,074 (gốc), **+0,184** (strict) | +0,102 / +0,264 | **Đóng góp lớn nhất, không phụ thuộc thứ tự** |
| FAN-IN | +0,021 (gốc); không có ở strict | không | Chỉ có ích khi dữ liệu dài hơn cửa sổ |
| FAN-OUT | +0,013 (gốc); không có ở strict | không | Như trên |
| Rapid transfer | +0,022 (gốc); không có ở strict | không | Tín hiệu trùng với phần rò rỉ thứ tự |
| Intermediary | +0,023 (gốc); không có ở strict | không | Như trên |
| FAN-IN + FAN-OUT + Intermediary cùng lúc | +0,026 (gốc); **+0,011 [+0,003; +0,020] (strict)** | không | **Phần bổ sung duy nhất có ích ở cả hai bản trên HI-Medium** |
| DRRE (trộn thứ hạng) | +0,019 | +0,001 | Có ích trên HI-Medium; cần học lại DRRE trên cột strict trước khi dùng cho dữ liệu thật |

Nhận xét: trên bản gốc, từng nhóm RFD đều giúp khoảng +0,02. Trên bản strict, từng nhóm riêng lẻ lại không giúp. Khả năng cao là một phần "lợi ích" ở bản gốc đến từ việc các cột RFD tương tác với tín hiệu thứ tự. Chỉ khi gộp đủ ba nhóm mạng (FAN-IN, FAN-OUT, Intermediary) thì lợi ích mới còn lại sau khi bỏ rò rỉ.
