"""第 2 階段探索性分析的彙總函式。"""

from __future__ import annotations

import pandas as pd
import pytest

from bluefin import eda


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    if not eda.PANEL_PATH.exists():
        pytest.skip("尚未產生 data/processed/daily_panel.parquet")
    return eda.load_panel()


def test_excludes_2000_2001(panel: pd.DataFrame) -> None:
    assert panel["season"].min() == 2002


def test_price_ok_excludes_first_tuna(panel: pd.DataFrame) -> None:
    ok = panel.loc[panel["price_ok"]]
    assert not ok["is_first_tuna"].any()
    assert (ok["total_supply_kg"] > 0).all()
    assert ok["log_price"].notna().all()


def test_season_table(panel: pd.DataFrame) -> None:
    t = eda.season_table(panel)
    assert list(t.index) == list(range(2002, 2027))
    assert t.loc[2026, "total_t"] == pytest.approx(2274, abs=1)
    # 控制季內天數後，大多數年份的量價斜率為負
    assert (t["elasticity_ctrl_day"] < 0).mean() > 0.9
