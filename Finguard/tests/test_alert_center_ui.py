"""Trang Alert Center: lọc, chạy lại, xoá bộ lọc và đổi trạng thái xử lý không được làm hỏng trang."""
import sys
from pathlib import Path

import pytest

PROTO = Path(__file__).resolve().parents[1] / "prototype"
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

import investigation  # noqa: E402,F401  nạp mô-đun dữ liệu trước, vì AppTest thêm views/ (có tệp trùng tên) vào sys.path


@pytest.fixture()
def page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROTO / "views" / "alert_center.py"), default_timeout=180)
    at.session_state["user"] = "u_mgr"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _queue(at) -> int:
    text = next(m.value for m in at.markdown if "Hàng đợi cảnh báo" in m.value)
    return int(text.split("·")[1].split("<")[0].strip().replace(".", ""))


def test_loc_va_xoa_bo_loc(page):
    total = _queue(page)
    page.run()                                                   # chạy lại không đổi gì
    assert not page.exception and _queue(page) == total
    page.multiselect(key="al_lv").set_value(["critical"]).run()
    n_crit = _queue(page)
    assert not page.exception and 0 < n_crit < total
    page.selectbox(key="al_hr").select_index(0).run()
    assert not page.exception and 0 < _queue(page) < n_crit
    next(b for b in page.button if b.label == "Xoá bộ lọc").click().run()
    assert not page.exception and _queue(page) == total


def test_khong_co_ket_qua_van_hien_huong_dan(page):
    page.text_input(key="al_q").set_value("khong-co-that").run()
    assert not page.exception and _queue(page) == 0 and page.info


def test_doi_trang_thai_xu_ly_khong_doi_muc_rui_ro(page):
    box = next(s for s in page.selectbox if s.label.startswith("Cập nhật trạng thái"))
    box.set_value("Đang điều tra").run()
    assert not page.exception
    assert list(page.session_state["alert_status"].values()) == ["Đang điều tra"]
    assert _queue(page) == 933
