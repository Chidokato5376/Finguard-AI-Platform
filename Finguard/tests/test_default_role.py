"""Vai đăng nhập mặc định của web demo."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "prototype"), str(ROOT)]


def test_default_role_is_widget_default(tmp_path, monkeypatch):
    """Mặc định phải nằm trong chính ô chọn: nếu chỉ gán session_state, bấm menu khi trang đang tải sẽ đổi vai
    sang người đầu danh sách (quản trị hệ thống)."""
    monkeypatch.setenv("FINGUARD_CASE_DB", str(tmp_path / "cases.sqlite"))
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "prototype/app.py"), default_timeout=90).run()
    assert not at.exception
    box = at.sidebar.selectbox(key="user")
    assert box.value == "u_mgr"
    assert box.proto.default == box.index != 0
