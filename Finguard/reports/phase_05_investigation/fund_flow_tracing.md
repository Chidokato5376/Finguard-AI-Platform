# Fund Flow Tracing — Truy vết dòng tiền (FA 2.0 Phase 5, Task 2)

*Logic: `investigation.trace()` và `investigation.inferred_links()`. Giao diện: tab **Truy vết dòng tiền** của Investigation Workspace.*

## 1. Hai loại đường đi, luôn hiển thị tách biệt

| | **Đường đi QUAN SÁT ĐƯỢC** | **Dòng tiền SUY LUẬN** |
|---|---|---|
| Định nghĩa | Chuỗi giao dịch **có thật**: bước k + 1 xuất phát từ tài khoản nhận ở bước k, xảy ra **sau** bước k (nhỏ hơn hẳn, bỏ cùng phút) và trong `max_hold` giờ | Ghép mỗi **khoản ra** của tài khoản trung gian với **khoản vào gần nhất trước nó** trong 72 giờ (Rapid Fund Dispersion Engine, Phase 4) |
| Mức chắc chắn | Mỗi cạnh là một giao dịch có trong dữ liệu; **chuỗi** là quan hệ thời gian và tài khoản, chưa chứng minh cùng một đồng tiền | Là **giả định của thuật toán** để đọc dòng tiền, **không** chứng minh tiền ra chính là tiền vào (không có số dư) |
| Hiển thị | Nét liền xanh; bảng "Đường đi QUAN SÁT ĐƯỢC" (tầng, thời điểm, từ, đến, USD, mức, mạng con) | Nét chấm hồng; bảng "Dòng tiền SUY LUẬN" (khoản vào, khoản ra, trung gian, giờ giữ tiền, USD ra/vào) |
| Phạm vi | Mọi giao dịch đã nạp: khung web, ngữ cảnh ±24 h, gói mạng lưới (358.231 giao dịch) | Chỉ giữa các giao dịch thuộc mạng con (76.327 liên kết) |

## 2. Thuật toán đường đi quan sát được

```
trace(account, direction, depth ≤ 4, max_hold_hours):
  forward : tầng 1 = các khoản RA của account (từ start)
            tầng k+1 = khoản RA của người nhận ở tầng k, thời điểm ∈ (t_k, t_k + max_hold]
  backward: tầng 1 = các khoản VÀO của account
            tầng k+1 = khoản VÀO của người gửi ở tầng k, thời điểm ∈ [t_k − max_hold, t_k)
  BFS, mỗi giao dịch xuất hiện một lần, dừng ở depth hoặc 400 giao dịch
```

Tra cứu khoản vào/ra theo tài khoản dùng chỉ mục sắp xếp và tìm nhị phân (1,6 s dựng một lần; mỗi lần truy vết 0,1–0,3 s).

## 3. Cách đọc

- **Sources** = tầng âm (hướng "tiền từ đâu"); **destinations** = tầng xa nhất (hướng "tiền đi đâu"); **intermediaries** = các tầng giữa; **layers** = số tầng; **connecting transactions** = bảng đường đi.
- Chọn một tài khoản bất kỳ trong tab Mạng lưới rồi bấm "🧭 Truy vết từ tài khoản này" để đổi điểm xuất phát.
- Chỉ số tóm tắt: số giao dịch trên đường đi, số tài khoản chạm tới, tổng USD ở tầng 1.

Ví dụ (cảnh báo TX-210258, tài khoản B006_82232F700, hướng tiền đi đâu, 3 tầng, giữ ≤ 72 h): 114 giao dịch quan sát được, 44 tài khoản; tầng 1 chuyển 61.644 USD; phần lớn cạnh tầng 1 thuộc mạng con FAN-OUT và RELAY.

## 4. Kiểm thử

- `test_truy_vet_dung_thu_tu_thoi_gian[forward|backward]`: mọi giao dịch tầng k > 1 nối với một giao dịch tầng k − 1 qua tài khoản chung, đúng thứ tự thời gian và trong 72 giờ.
- `test_lien_ket_suy_luan_chi_giua_giao_dich_da_cho`: dòng tiền suy luận chỉ trả về liên kết giữa các giao dịch được hỏi, và thời gian giữ tiền > 0.

## 5. Giới hạn

- Đường đi quan sát được tăng rất nhanh ở tài khoản hoạt động nhiều. Vì vậy có giới hạn 4 tầng và 400 giao dịch.
- Ghép "khoản vào gần nhất" có thể sai khi tài khoản có nhiều nguồn tiền. Đó là lý do luôn ghi rõ là **suy luận**.
- Không có số dư nên chưa thể dùng các phương pháp phân bổ dòng tiền (FIFO, LIFO, theo tỷ lệ). Nếu ngân hàng có số dư thực tế, có thể thay hàm ghép mà không đổi giao diện.
