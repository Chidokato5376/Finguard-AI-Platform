"""FA 2.0 Phase 2 — đặc trưng Rapid Fund Dispersion: đối chiếu tính tay trên mạng lưới biết trước.

Các phép kiểm chung (nhân quả khi thêm tương lai, không phụ thuộc thứ tự dòng, hữu hạn, dòng đầu
không có lịch sử) đã chạy cho mọi mô-đun trong tests/test_scenarios.py — file này kiểm Ý NGHĨA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.scenarios import REGISTRY, RFD_MODULES
from src.data.scenarios import rfd_config
from src.data.scenarios.stream import Stream

DAY_MIN = 24 * 60


def _rows(rows: list[tuple]) -> pd.DataFrame:
    """rows = (gửi, nhận, phút từ mốc, USD)."""
    frame = pd.DataFrame(rows, columns=["account_id", "counterparty_id", "minute", "amount_usd"])
    frame["timestamp"] = pd.Timestamp("2022-09-01") + pd.to_timedelta(frame.pop("minute"), unit="m")
    frame["channel"] = "ach"
    return frame


def _compute(name: str, rows: list[tuple]) -> dict[str, np.ndarray]:
    return REGISTRY[name].compute(Stream.from_frame(_rows(rows)))


def test_cua_so_mac_dinh_7_ngay():
    for name in RFD_MODULES:
        assert REGISTRY[name].WINDOW == 7 * 24 * 3600, name
        assert "W=604800" in REGISTRY[name].VERSION, name


def test_fan_in_gom_tien_vao_nguoi_nhan():
    out = _compute("rfd_fan_in", [
        ("B1_x", "B1_m", 0, 100.0),               # quá cũ với dòng cuối (8 ngày trước)
        ("B1_a", "B1_m", 2 * DAY_MIN, 100.0),
        ("B1_b", "B1_m", 2 * DAY_MIN + 10, 300.0),
        ("B1_a", "B1_m", 8 * DAY_MIN - 60, 600.0),  # trong 24 giờ gần nhất của dòng cuối
        ("B1_c", "B1_m", 8 * DAY_MIN + 1, 1.0),
    ])
    last = -1
    # Dòng cuối: cửa sổ [t − 7 ngày, t) chứa 3 khoản (a, b, a), 2 nguồn khác nhau, 1.000 USD.
    assert out["rfi_r_log_n_in_w"][last] == pytest.approx(np.log1p(3))
    assert out["rfi_r_log_n_src_w"][last] == pytest.approx(np.log1p(2))
    assert out["rfi_r_log_in_usd_w"][last] == pytest.approx(np.log1p(1000), rel=1e-6)
    assert out["rfi_r_src_diversity_w"][last] == pytest.approx(2 / 3, rel=1e-6)
    assert out["rfi_r_recent_share"][last] == pytest.approx(0.6, rel=1e-6)
    # Dòng đầu: chưa có lịch sử.
    assert out["rfi_r_src_diversity_w"][0] == -1 and out["rfi_r_recent_share"][0] == -1


def test_fan_out_phan_tan_tu_nguoi_gui():
    out = _compute("rfd_fan_out", [
        ("B1_s", "B1_p", 0, 500.0), ("B1_s", "B1_q", 60, 500.0),
        ("B1_s", "B1_p", 120, 500.0), ("B1_s", "B1_r", 180, 50.0),
    ])
    assert out["rfo_s_log_n_out_w"][-1] == pytest.approx(np.log1p(3))
    assert out["rfo_s_log_n_dst_w"][-1] == pytest.approx(np.log1p(2))
    assert out["rfo_s_dst_diversity_w"][-1] == pytest.approx(2 / 3, rel=1e-6)
    assert out["rfo_s_log_out_usd_w"][-1] == pytest.approx(np.log1p(1500), rel=1e-6)
    # Ba khoản trước bằng nhau → độ lệch chuẩn log = 0 (chia đều); 1 khoản → chưa đủ (−1).
    assert out["rfo_s_log_amt_std_w"][-1] == pytest.approx(0.0, abs=1e-6)
    assert out["rfo_s_log_amt_std_w"][1] == -1


def test_chuyen_tiep_qua_tai_khoan_trung_gian():
    out = _compute("rfd_rapid_transfer", [
        ("B1_x", "B1_m", 0, 1000.0),     # nhận
        ("B1_y", "B1_m", 60, 1000.0),    # nhận
        ("B1_m", "B1_p", 120, 900.0),    # chuyển đi lần 1
        ("B1_m", "B1_q", 180, 1100.0),   # chuyển đi lần 2
    ])
    i, j = 2, 3
    assert out["rrt_s_log_n_src_w"][i] == pytest.approx(np.log1p(2))
    assert out["rrt_s_log_in_usd_w"][i] == pytest.approx(np.log1p(2000), rel=1e-6)
    assert out["rrt_s_log_hold_first_min_w"][i] == pytest.approx(np.log1p(120), rel=1e-6)
    assert out["rrt_s_log_hold_last_min_w"][i] == pytest.approx(np.log1p(60), rel=1e-6)
    # Tổng ra (kể cả giao dịch này) / tổng vào: 900/2000 rồi (900+1100)/2000.
    assert out["rrt_s_out_in_ratio_w"][i] == pytest.approx(0.45, rel=1e-6)
    assert out["rrt_s_out_in_ratio_w"][j] == pytest.approx(1.0, rel=1e-6)
    # Số khoản ra kể từ khoản nhận cuối (phút 60): 0 rồi 1.
    assert out["rrt_s_log_n_out_since_last_in"][i] == pytest.approx(0.0)
    assert out["rrt_s_log_n_out_since_last_in"][j] == pytest.approx(np.log1p(1))
    assert 0.85 < out["rrt_s_amt_sim_mean_in_w"][i] < 1.0
    # Người gửi chưa từng nhận: −1 / 0.
    assert out["rrt_s_log_hold_first_min_w"][0] == -1 and out["rrt_s_amt_sim_mean_in_w"][0] == 0


def test_chuyen_tiep_bo_khoan_nhan_cung_phut():
    """Khoản nhận cùng phút với khoản chuyển KHÔNG được coi là quá khứ (thứ tự trong phút vô nghĩa)."""
    out = _compute("rfd_rapid_transfer", [("B1_x", "B1_m", 5, 1000.0), ("B1_m", "B1_p", 5, 1000.0)])
    assert out["rrt_s_log_n_src_w"][1] == 0 and out["rrt_s_out_in_ratio_w"][1] == -1


def test_chuyen_tiep_bo_khoan_nhan_ngoai_cua_so():
    out = _compute("rfd_rapid_transfer", [("B1_x", "B1_m", 0, 1000.0),
                                          ("B1_m", "B1_p", 7 * DAY_MIN + 1, 1000.0)])
    assert out["rrt_s_log_hold_first_min_w"][1] == -1


def test_do_sau_chuoi_trung_gian():
    # a → b → c → d → e → f → g, mỗi bước cách 30 phút.
    accounts = list("abcdefg")
    rows = [(f"B1_{accounts[k]}", f"B1_{accounts[k + 1]}", 30 * k, 100.0) for k in range(6)]
    out = _compute("rfd_intermediary", rows)
    # Người gửi của dòng k đứng sau k tầng chuyển tiếp; chặn ở 4.
    np.testing.assert_array_equal(out["rim_s_chain_depth_w"], [0, 1, 2, 3, 4, 4])
    # Khoản vào của người gửi đến từ một tài khoản trung gian từ dòng thứ 3 trở đi.
    np.testing.assert_allclose(out["rim_s_log_n_in_from_intermediary_w"], np.log1p([0, 0, 1, 1, 1, 1]),
                               rtol=1e-6)


def test_nguoi_nhan_la_tai_khoan_chuyen_tiep():
    out = _compute("rfd_intermediary", [
        ("B1_x", "B1_m", 0, 100.0),   # m nhận
        ("B1_m", "B1_y", 10, 100.0),  # m chuyển đi
        ("B1_z", "B1_m", 20, 100.0),  # giao dịch tới m: m vừa nhận vừa chuyển trong cửa sổ
        ("B1_z", "B1_k", 30, 100.0),  # k chưa làm gì
    ])
    np.testing.assert_array_equal(out["rim_r_is_forwarder_w"], [0, 0, 1, 0])


def test_cau_hinh_doc_tu_file_va_kiem_tra_gioi_han(tmp_path, monkeypatch):
    good = tmp_path / "ok.yaml"
    good.write_text("rfd:\n  window_hours:\n    fan_in: 48\n  recent_hours: 6\n  chain_depth_cap: 3\n",
                    encoding="utf-8")
    cfg = rfd_config.load(good)
    assert cfg.window("fan_in") == 48 * 3600 and cfg.window("fan_out") == 168 * 3600
    assert cfg.recent == 6 * 3600 and cfg.chain_depth_cap == 3

    bad = tmp_path / "bad.yaml"
    bad.write_text("rfd:\n  window_hours:\n    fan_out: 400\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fan_out"):
        rfd_config.load(bad)

    monkeypatch.setenv(rfd_config.ENV, str(good))
    assert rfd_config.load().window("fan_in") == 48 * 3600


# --------------------------------------------------------------------------
# base_strict — 14 đặc trưng gốc không phụ thuộc thứ tự dòng cùng phút (Task 4)
# --------------------------------------------------------------------------

def test_base_strict_bo_dong_cung_phut_va_dem_dung():
    out = _compute("base_strict", [
        ("B1_a", "B1_x", 0, 100.0),
        ("B1_a", "B1_y", 0, 300.0),     # cùng phút với dòng trên: KHÔNG thấy nhau
        ("B1_a", "B1_x", 10, 200.0),
        ("B1_z", "B1_a", 20, 50.0),     # a nhận
        ("B1_a", "B1_w", 30, 1000.0),
    ])
    np.testing.assert_allclose(out["bs_log_n_prior"], np.log1p([0, 0, 2, 0, 3]))
    np.testing.assert_allclose(out["bs_log_n_distinct_cp"], np.log1p([0, 0, 2, 0, 2]))
    np.testing.assert_array_equal(out["bs_new_counterparty"], [1, 1, 0, 1, 1])
    assert out["bs_log_gap"][0] == -1 and out["bs_log_gap"][2] == pytest.approx(np.log1p(600))
    # Dòng cuối: a đã chi 600 USD, đã thu 50 USD.
    assert out["bs_log_amt_out_prior"][-1] == pytest.approx(np.log1p(600), rel=1e-6)
    assert out["bs_log_amt_in_prior"][-1] == pytest.approx(np.log1p(50), rel=1e-6)
    assert out["bs_passthrough_ratio"][-1] == pytest.approx(50 / 600, rel=1e-6)
    assert out["bs_flow_imbalance"][-1] == pytest.approx((50 - 600) / 650, rel=1e-6)


def test_base_strict_khong_doi_khi_dao_thu_tu_trong_phut():
    rows = [("B1_a", "B1_x", 0, 100.0), ("B1_a", "B1_y", 0, 300.0), ("B1_b", "B1_a", 0, 70.0),
            ("B1_a", "B1_x", 5, 200.0)]
    forward = _compute("base_strict", rows)
    backward = _compute("base_strict", rows[2::-1] + rows[3:])
    perm = [2, 1, 0, 3]
    for feature, values in forward.items():
        np.testing.assert_array_equal(backward[feature], values[perm], err_msg=feature)
