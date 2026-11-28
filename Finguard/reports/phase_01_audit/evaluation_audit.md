# Evaluation Audit (Phase 1)

## 1. Chia tập

| Mục | Hiện trạng | Đánh giá |
|---|---|---|
| Phương pháp | `time_based_split`: sắp theo thời gian (ổn định), cắt theo **số dòng** 70/15/15, sau khi tách phần đuôi (`drift`) | ✅ Không xáo trộn |
| Mốc HI-Medium | train ≤ 12/09 14:19 · val ≤ 15/09 01:24 · test ≤ 16/09 23:59 | ✅ |
| Phút biên | Cắt theo chỉ số dòng nên **cùng một phút có thể nằm ở hai split** (train kết thúc 14:19, val bắt đầu 14:19) | ⚠ Nhỏ; docstring ghi "không chồng lấn" là chưa chính xác |
| Mã hóa danh mục, tỷ giá USD | Học chỉ trên train | ✅ |
| Test AMLWorld | **Chưa từng được đánh giá** (không có file kết quả nào đọc `amlworld_test` của HI-Small/HI-Medium; các file `*_test.json` trong `reports/eval` là PaySim/IEEE cũ) | ✅ Còn nguyên cho đánh giá độc lập cuối |

## 2. Rò rỉ (leakage)

| Loại | Kết luận | Bằng chứng |
|---|---|---|
| Rò rỉ thời gian ở đặc trưng kịch bản | ✅ Không phát hiện | Cửa sổ `[t−W, t)` loại cả dòng cùng phút; `tests/test_scenarios.py` kiểm bất biến nhân quả |
| Rò rỉ thời gian ở 18 đặc trưng gốc | ⚠ Rủi ro thấp–trung bình | Tích lũy theo **thứ tự dòng**: giao dịch cùng phút đứng trước trong file được coi là "quá khứ". Thứ tự trong phút của AMLWorld không mang nghĩa → kết quả phụ thuộc thứ tự file. Chưa đo mức ảnh hưởng |
| Rò rỉ đặc trưng | ✅ Đã xử lý | `is_fx` (dấu hiệu loại trừ do bộ sinh) bị loại khỏi mô hình; tuổi tài khoản v1 ("đồng hồ") thay bằng v2 chặn 3 ngày |
| Rò rỉ nhãn | ✅ Không phát hiện | `label`, `laundering_pattern` không nằm trong 28 cột; Patterns chỉ dùng để đánh giá |
| Đuôi dữ liệu | ✅ Đã tách | 4.084 nhãn dương / 6.987 dòng (HI-Medium) không vào train/val/test |
| Chồng lấn mạng lưới giữa các split | ⚠ **Trung bình** | 47% vụ HI-Medium có giao dịch ở ≥ 2 split (338 vụ train+val). Mô hình có thể đã thấy một phần chính mạng lưới đó khi học |
| Đặc trưng kênh | ⚠ Lưu ý diễn giải | ACH chứa ~87% nhãn dương; `channel_encoded` có tầm quan trọng hoán vị lớn nhất (0,58 trên khung mẫu). Không phải rò rỉ, nhưng là đặc tính của bộ sinh |

## 3. Mất cân bằng lớp

Tỷ lệ dương trong vũ trụ chấm điểm val HI-Medium: 5.489 / 4.603.545 = **0,119%** (≈ 1 : 838). Xử lý: GBDT `class_weight='balanced'`; DRRE `pos_weight = 929,9`. Chỉ số chính đúng hướng (AUPRC, Precision@K), không dùng Accuracy.

## 4. Chỉ số đã đo và cách đo

| Chỉ số | Đã đo? | Nơi đo | Ghi chú |
|---|---|---|---|
| PR-AUC (AUPRC) | ✅ | `scripts/leaderboard.py` (`weighted_ap`, xử lý điểm hòa) | Chỉ số chính |
| ROC-AUC | ✅ | 〃 | Ít ý nghĩa khi mất cân bằng; chỉ để tham khảo |
| Precision@K | ✅ gián tiếp | `caught@500/1000/2000` (Precision@K = caught/K) | GBDT 28: 485/500 = 97,0% |
| Recall@K | ⚠ Một phần | Recall theo kiểu hình trong 2.000 cảnh báo đầu; recall tại ngưỡng 🔴/🟡 | Chưa có bảng Recall@K tổng quát |
| F1 | ✅ | `best_f1` | **Ngưỡng chọn trên chính tập đo → lạc quan** (bảng xếp hạng đã ghi chú) |
| KTC 95% | ✅ | Bootstrap ghép cặp 300 vòng cho Δ AUPRC | Tốt |
| Ma trận nhầm lẫn | ✅ | Dựng lại từ số đã lưu (`inference.confusion_at_*`) | Tại ngưỡng chọn trên val |
| Thời gian huấn luyện / suy luận | ⚠ Rời rạc | Log R7; web đo GBDT ~150k GD/s, DRRE ~800 GD/s | Chưa có bảng benchmark chuẩn |
| Hiệu chỉnh xác suất | ⚠ | Isotonic học trên val | Chưa có Brier/ECE; đánh giá trên cùng tập học |

## 5. Chọn ngưỡng

| Mức | Quy tắc | Ngưỡng | P / R báo cáo | Vấn đề |
|---|---|---|---|---|
| 🔴 Chặn ngay | Ngưỡng F1 tốt nhất trên val | top 0,077% | 79,5% / 51,2% | Chọn và báo cáo trên **cùng** val → lạc quan |
| 🟡 Cần xác minh | Đủ bắt 70% vụ trên val | top 0,319% | 26,2% / 70,0% | 〃 |
| Trọng số trộn w = 0,05 | Chọn trên nửa đầu val | — | +0,018 [0,010; 0,027] đo trên nửa sau | ✅ Cách làm sạch |

## 6. Độ ổn định theo seed

- **Mọi kết quả AMLWorld đều chỉ có một seed (42).** `reports/gate1/summary.md` tự ghi "Seed: 42"; các khoảng [min; max] trong đó suy biến.
- GBDT không dừng sớm nên gần như tất định với cùng dữ liệu → biến động seed nhỏ nhưng **chưa đo**.
- DRRE: biến động seed **chưa đo** trên AMLWorld (chỉ có s43/s44 trên PaySim cũ). Chênh lệch DRRE so với GBDT lớn (−0,17 AUPRC) nên khó đảo chiều; còn mức lợi +0,018 khi trộn thì **cần nhiều seed** mới khẳng định chắc.

## 7. Mức độ kiểm định của từng kết quả đang công bố

| Kết quả | Mức kiểm định |
|---|---|
| GBDT 28: AUPRC 0,5942, caught@500 = 485, ROC 0,9881 (val HI-Medium) | Đo trên val; val đã được dùng nhiều lần để chọn cấu hình (R1–R7) → **chưa độc lập** |
| Thêm 3 mô-đun kịch bản: +0,079 [0,067; 0,088] (HI-Medium) và +0,106 (HI-Small) | Có KTC bootstrap; 1 seed; trên val |
| DRRE R7 AUPRC 0,4216; trộn +0,018 | Checkpoint chọn theo val; w chọn trên nửa đầu, đo nửa sau (sạch hơn); 1 seed |
| Ngưỡng 🔴 P 79,5% / R 51,2% | Trong mẫu (in-sample) |
| Recall theo kiểu hình | Trên val, chưa tách vụ chồng lấn split |
| 151 cụm, 81% GD trong cụm là rửa tiền | Trên khung 3 giờ + ngữ cảnh của val; chỉ là kiểm chứng mô tả |
| QAPE 5 vs 2 vụ | Một lô 20 cảnh báo; chi phí xử lý giả định |
| Tái lập GBDT (lệch 3e-8), SHAP cộng tính (1e-14), 402 test | ✅ Đã kiểm chứng |

**Kết luận:** chưa có con số nào trên AMLWorld được kiểm định độc lập. Tập test HI-Medium còn nguyên — đây là điều kiện để Phase 8 đánh giá độc lập một lần duy nhất, sau khi đã chốt mô hình và ngưỡng chỉ bằng val.

## 8. Đề xuất

1. Từ Phase 3: tách val thành **val-chọn** (nửa đầu) và **val-báo cáo** (nửa sau) cho mọi lựa chọn ngưỡng/hiệu chỉnh/cấu hình — giống cách đã làm với w.
2. Báo cáo kèm phiên bản "chỉ vụ nằm trọn trong val".
3. Đo ảnh hưởng thứ tự cùng phút: tính lại 18 đặc trưng gốc với quy tắc `[t−W, t)` (như mô-đun kịch bản) trên HI-Small, so AUPRC.
4. GBDT: 5 seed (thay `random_state`, có xáo hàng) — rẻ; DRRE: tối thiểu 3 seed trên HI-Small trước khi khẳng định lợi ích trộn.
5. Bổ sung Recall@K, FPR tại K, Brier/ECE cho hiệu chỉnh.
