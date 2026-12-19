# Tích hợp ANPI 1.1: dự báo mạng lưới

Giai đoạn 1 (chuẩn bị) và 2 (dự báo xếp hạng) của kế hoạch, làm ngày 20/12/2026. ANPI **không** ghi vào điểm rủi ro và
**không** tạo cảnh báo; có test chặn mã chấm điểm nạp phần này.

## Luồng

```
HI-Medium train+val ──► src/forecast/bridge.py ──► events.csv từng kỳ ──► ANPI (môi trường riêng)
                              │ (USD, UTC, bỏ nhãn, bỏ tự chuyển)              │ scripts/anpi_runner.py
                              ▼                                                ▼
                    nhãn để riêng, không gửi                            forecast.json (thứ hạng)
                                                                               │
web (chỉ đọc) ◄── prototype/bundle/network_forecast/ ◄── src/forecast/outcomes.py, bundle.py
```

Mỗi kỳ có tệp riêng cắt đúng lúc lập dự báo, nên ANPI không có đường nào thấy dữ liệu sau đó.

## Chạy lại

```powershell
python -X utf8 scripts/anpi_forecast.py --slice confirm --bundle          # khoảng 4 phút, dùng lại kỳ đã tính
python -X utf8 scripts/anpi_forecast.py --slice confirm --bundle --force  # tính lại từ đầu
```

- Cấu hình: `config/anpi_forecast.yaml`. Đổi cấu hình thì phải ghi vào `reports/anpi_integration/PROTOCOL.md`.
- Khi có vụ đã duyệt: `--confirmed vu.csv` với các cột `account, confirmed_at, approved_by`. Thiếu người duyệt thì bị từ chối.

## Cài ANPI trên máy khác

ANPI nằm ngoài repo, mặc định ở `../../anpi_runtime` (đổi bằng biến `FINGUARD_ANPI_HOME`). Cần hai thứ bên trong:
1. `anpi-1.1-fg/`: gói ANPI-1.1-dev gốc đã áp `anpi-1.1-finguard.patch` (`git apply`).
2. `.venv/`: Python 3.11 trở lên, cài `pip install -e anpi-1.1-fg`. Máy hiện tại dùng Python 3.12.

Web không cần ANPI: chỉ cần thư mục `prototype/bundle/network_forecast/` (0,15 MB).

## Bản sửa trong ANPI

| Việc | Tệp |
|---|---|
| Truyền số kịch bản thay vì số tài khoản khi phát lại | `experiments/real_data/run_real.py`, `experiments/v1_2/netsim_eval/run.py` |
| Tuỳ chọn `local_candidates="before_pair"`: tính ứng viên trước khi cặp mới xuất hiện | `anpi/aml/netsim.py` |
| Bảng xác suất tính một lần mỗi kịch bản, kết quả giống hệt | `anpi/aml/netsim.py` |
| Lệnh mẫu thêm `--horizons` cho vừa độ dài dữ liệu | `docs/REAL_DATA_RUNBOOK.md`, `docs/HUONG_DAN_VI.md` |
| Tuỳ chọn `feature_set="log_days"` cho dự báo đối tác mới | `anpi/aml/counterparties.py` |

Mặc định của ANPI không đổi. Test phần AML: 88/88 đạt (81 gốc, 7 mới). Bộ test đầy đủ có khoảng 14 test không đạt trên
Windows, ở cả bản gốc lẫn bản sửa (phần lớn cần `SIGALRM`, `resource` của Linux); không test nào thuộc phần AML.

## Kết quả trên lát xác nhận

Giao thức khóa trước khi chạy. 625 ngân hàng, 141.858 giao dịch, 24.551 tài khoản, 4 kỳ (09–12/09), nhìn trước 3 ngày.

| Danh sách | ANPI (AP) | Mốc đơn giản tốt nhất (AP) | Kết luận |
|---|---|---|---|
| Tài khoản sắp có thêm ≥ 2 đối tác | 0,502 | 0,492 (số ngày từng có đối tác mới) | Đạt: hơn cả hai mốc ở 4/4 kỳ, mức hơn nhỏ |
| Cụm sắp chuyển tiền ra ngoài | 0,621 | 0,839 (đã chuyển ra ngoài trong 7 ngày qua) | Không đạt: web xếp theo mốc đơn giản |

- Trong 100 tài khoản đứng đầu, ANPI đúng 52–60; chọn bừa thì đúng chưa tới 1. Hai cách đơn giản cũng đúng 52–59, tức là
  phần lớn sức dự báo đến từ thói quen của chính tài khoản.
- 34/35 lần cụm "mở rộng" theo định nghĩa của ANPI là chuyển cho đối tác đã quen. Danh sách cụm vì vậy không được gọi là
  "mạng đang hình thành".
- Không có vụ đã xác nhận nào được gửi cho ANPI, nên phần tìm tài khoản ẩn (NRS) chưa dùng.
- Giới hạn: dữ liệu mô phỏng 14 ngày, 4 kỳ chồng lên nhau, kỳ hiện tại (13/09 12:00) chưa chấm được.
