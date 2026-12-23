# Tích hợp ANPI 1.1: dự báo và mô phỏng mạng lưới

Cả năm giai đoạn của kế hoạch, làm ngày 20/12/2026. Giai đoạn 4 **không đạt**, giai đoạn 5 có công cụ nhưng chưa có vụ thật để chấm. ANPI **không** ghi vào điểm rủi ro và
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
python -X utf8 scripts/anpi_simulate.py --slice dev                       # chấm mô phỏng trên lát phát triển, khoảng 5 phút
python -X utf8 scripts/anpi_simulate.py --bundle                          # dựng lại gói kịch bản phong toả cho web
python -X utf8 scripts/anpi_feedback.py                                   # đếm tài khoản thuộc vụ đã duyệt
python -X utf8 scripts/anpi_feedback.py --export D:\ngoai_repo\vu.csv     # xuất cho --confirmed, tệp phải nằm ngoài repo
```

- Cấu hình: `config/anpi_forecast.yaml`. Đổi cấu hình thì phải ghi vào `reports/anpi_integration/PROTOCOL.md`.
- Khi có vụ đã duyệt: `--confirmed vu.csv` với các cột `account, confirmed_at, approved_by`. Thiếu người duyệt thì bị từ chối.

## Cài ANPI trên máy khác

ANPI nằm ngoài repo, mặc định ở `../../anpi_runtime` (đổi bằng biến `FINGUARD_ANPI_HOME`). Cần hai thứ bên trong:
1. `anpi-1.1-fg/`: gói ANPI-1.1-dev gốc đã áp `anpi-1.1-finguard.patch` (`git apply`).
2. `.venv/`: Python 3.11 trở lên, cài `pip install -e anpi-1.1-fg`. Máy hiện tại dùng Python 3.12.

Web không cần ANPI: chỉ cần thư mục `prototype/bundle/network_forecast/` (0,22 MB).

## Bản sửa trong ANPI

| Việc | Tệp |
|---|---|
| Truyền số kịch bản thay vì số tài khoản khi phát lại | `experiments/real_data/run_real.py`, `experiments/v1_2/netsim_eval/run.py` |
| Tuỳ chọn `local_candidates="before_pair"`: tính ứng viên trước khi cặp mới xuất hiện | `anpi/aml/netsim.py` |
| Bảng xác suất tính một lần mỗi kịch bản, kết quả giống hệt | `anpi/aml/netsim.py` |
| Lệnh mẫu thêm `--horizons` cho vừa độ dài dữ liệu | `docs/REAL_DATA_RUNBOOK.md`, `docs/HUONG_DAN_VI.md` |
| Tuỳ chọn `feature_set="log_days"` cho dự báo đối tác mới | `anpi/aml/counterparties.py` |
| Bộ mô phỏng mới theo lịch tuần, có kịch bản phong toả | `anpi/aml/netsim_calendar.py` |

Mặc định của ANPI không đổi. Test phần AML: 97/97 đạt (81 gốc, 16 mới). Bộ test đầy đủ có khoảng 14 test không đạt trên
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

## Giai đoạn 4: mô phỏng quy mô toàn mạng (không đạt)

Giao thức: `reports/anpi_integration/PROTOCOL_SIMULATION.md`, khóa trước khi chạy lát `confirm2` (ngân hàng chưa từng dùng, nhưng cùng
những ngày lịch với các lát trước). Chạy một lần, không chỉnh lại.

| Điều kiện | ANPI gốc | Bản theo lịch | Kết luận |
|---|---|---|---|
| Khoảng 80% chứa đúng 70–90% | 8% | 75% | Đạt |
| Số cặp mới lệch không quá 10% (3 ngày) | 396% | 10,55% | Không đạt, sát nút |
| Điểm năng lượng thấp hơn phát lại dữ liệu cũ (10,87) | 38,1 | 1,53 (hơn 8/8 lần) | Đạt |

Vì thiếu một điều kiện, web chỉ hiện kết quả kiểm định, không hiện dự báo số giao dịch hay số cặp mới của toàn mạng.

Trong HI-Medium, số giao dịch của mỗi tài khoản gần như giống hệt giữa các ngày cùng loại và số cặp mới mỗi ngày gần như không đổi. Đây là
đặc điểm của bộ sinh dữ liệu, nên mức đúng ở trên không suy ra được cho dữ liệu ngân hàng thật.

## Giai đoạn 3: kịch bản phong toả

- **Con số chính** lấy từ số giao dịch tài khoản đã gửi đúng các ngày đó của tuần trước. Trên `confirm2` cách này sai trung bình 0,25 giao dịch,
  mô phỏng ANPI sai 0,46, nên theo giao thức web dùng cách đơn giản.
- **Khoảng** 10–90% của 100 kịch bản là của ANPI. Nó chứa số thật ở 98% tài khoản: dùng được, nhưng rộng hơn cần thiết.
- **Kết luận rõ / không rõ** theo từng tài khoản: rõ khi số giao dịch bị chặn lớn hơn một độ lệch chuẩn của số giao dịch các đối tác nhận.
- Gói web có 1.449 tài khoản dính cảnh báo: 712 tác động rõ, 628 không phân biệt được với dao động, 109 không có gì để chặn.
- 77 tài khoản (5%) có con số chính nằm ngoài khoảng ANPI. Ở nhóm tác động rõ, web ghi thẳng là hai cách tính chưa khớp.

Giới hạn: không mô phỏng việc khách hàng chuyển sang tài khoản khác, không tính dây chuyền sang tài khoản thứ ba, và không ai quan sát được
kết quả của một lần phong toả thật để đối chiếu.

**Thay đổi sau khi đã chấm `confirm2`:** gói web cho mô hình học tới 00:00 ngày 13/09, không phải tới lúc lập kịch bản 12:00. Lý do: tài khoản trong
gói được chọn vì bị cảnh báo đúng sáng hôm đó, nên buổi sáng có số cặp mới cao bất thường (2.547 so với 590–990 mỗi ngày của bốn ngày trước) và kéo
lệch mô hình. Trước khi sửa, 13% tài khoản có con số chính ngoài khoảng. Lựa chọn này được thấy trên chính gói web;
kết quả của `confirm2` không bị ảnh hưởng vì ở đó mốc lập luôn là 00:00. Đã kiểm định ở vòng hai, xem dưới.

`PROTOCOL.sha256` giữ mã của `config/anpi_forecast.yaml` lúc khóa giai đoạn 2. Tệp này sau đó được thêm mục `simulation`, nên mã hiện tại khác; phần
của giai đoạn 2 không đổi (bản cũ: commit `874338b`).

## Vòng hai: chạy lặp lại, không chỉnh mô hình

Giao thức: `reports/anpi_integration/PROTOCOL_SIMULATION_2.md`, khóa trước khi mở hai lát mới. Chạy: `--slice confirm3`, `--slice li`, thêm `--noon`
cho kịch bản lập lúc 12:00.

| Lát | Khoảng 80% chứa đúng | Số cặp mới lệch | Điểm năng lượng (phát lại) | Đủ ba điều kiện |
|---|---|---|---|---|
| `confirm2` (lần chấm chính) | 75% | 10,55% | 1,53 (10,87) | Không |
| `confirm3` (HI-Medium, ngân hàng khác) | 77% | 3,2% | 1,14 (9,68) | Có |
| `li` (LI-Medium, train và val) | 73% | 6,3% | 1,21 (9,73) | Có |

Trung bình ba lát, số cặp mới lệch 6,7%. Mức trượt ở vòng một phần nhiều do dao động của lát đó, nhưng **kết luận "không đạt" giữ nguyên** và web vẫn
không hiện dự báo toàn mạng, đúng như giao thức. Điểm yếu lặp lại ở cả ba lát: khoảng của "độ tập trung bên nhận" chỉ đúng 0–13% số lần.

Kịch bản phong toả lập lúc 12:00, 236 tài khoản vừa mở đối tác mới, 6 kỳ:
1. Khoảng chứa số thật ở 227/236 tài khoản (96%): đạt. Nhưng chỉ 18 tài khoản có gửi trong kỳ, và trong số đó khoảng chỉ đúng 10.
2. Học tới 00:00 tốt hơn học tới 12:00 ở 6/6 kỳ: đạt, web giữ cách này.
3. Con số chính "tuần trước" sai 0,17, mô phỏng sai 0,16: **không đạt**, web ghi rõ. Chênh lệch nhỏ và nhóm có gửi quá ít, nên chưa đủ căn cứ để đổi.

## Giai đoạn 5: vòng phản hồi

- `scripts/anpi_feedback.py` mở cơ sở dữ liệu hồ sơ **chỉ để đọc**, lấy tài khoản thuộc vụ kết luận STR có lần quyết định cuối là duyệt, bỏ hồ sơ minh họa.
- `reports/anpi_integration/track_record.csv` là sổ theo dõi độ đúng từng kỳ. Bốn kỳ đã có: danh sách tài khoản hơn cách đơn giản cả bốn (theo AP), danh sách
  cụm kém cả bốn.
- Điều kiện "đủ vụ xác nhận" **chưa đạt**: hiện có 0 tài khoản thật, cần ít nhất 30. Ngưỡng 30 là lựa chọn của nhóm, đặt cao hơn mức 15–20 ca
  mỗi kỳ từng không đủ để kết luận.
