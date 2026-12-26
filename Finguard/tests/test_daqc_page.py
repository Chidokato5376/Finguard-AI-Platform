"""Trang Nghiên cứu DAQC: số liệu tự khớp và trang mở được."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "prototype"), str(ROOT)]
import daqc  # noqa: E402


def test_totals_match():
    r = daqc.results()
    s = r["hi_small"]["solvers"]
    assert sum(x["runs"] for x in s) == sum(x["valid"] for x in s) == r["hi_small"]["valid"][0] == 81
    assert sum(sum(x[2]) for x in r["hypotheses"]["rows"]) == 8


def test_sweep_counts_are_plausible():
    sweep = daqc.results()["sweep"]
    for loop in ("loop1", "loop2"):
        rows = {k: v for k, v in sweep[loop].items() if k != "n"}
        assert all(isinstance(v, int) and 0 <= v <= sweep["problems"] for row in rows.values() for v in row)
        assert rows["Exact cổ điển"] == [sweep["problems"]] * 3
    assert sweep["loop1"]["QAOA"] == [35, 33, 15]


def test_example_optimum_never_worse_than_top_k():
    score, overlap, _ = daqc.example()
    for k in range(2, 7):
        for w in (0, .3, .6, 1):
            assert daqc.value(daqc.best_group(score, overlap, k, w), score, overlap, w) >= daqc.value(range(k), score, overlap, w)


def test_page_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "prototype/views/daqc.py"), default_timeout=60).run()
    assert not at.exception
    assert any("chưa" in i.value and "lợi thế lượng tử" in i.value for i in at.info)
