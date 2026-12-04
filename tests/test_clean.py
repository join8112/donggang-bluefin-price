"""每日面板（clean.py、features.py）與規格第 4 節健全性檢查。

只用 repo 內的 2024 東港 fixture 就能跑的測試一律執行；需要全部年份原始資料的測試，
在資料不存在時自動略過（先跑 ``python -m bluefin.fetch_efish`` 再跑 ``python -m bluefin.clean``）。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bluefin.clean import PANEL_PATH, build_daily_panel, load_market_data
from bluefin.features import load_season_rules, moon_features

FIXTURE = Path(__file__).parent / "fixtures" / "F916_2114_2024.html"


@pytest.fixture(scope="module")
def rules() -> dict:
    return load_season_rules()


@pytest.fixture(scope="module")
def panel2024(tmp_path_factory: pytest.TempPathFactory, rules: dict) -> pd.DataFrame:
    """只有 2024 東港資料時建出的面板（蘇澳、新港欄位全為 0）。"""
    raw = tmp_path_factory.mktemp("raw")
    shutil.copy(FIXTURE, raw / FIXTURE.name)
    long = load_market_data(raw_dir=raw, interim_dir=tmp_path_factory.mktemp("interim"))
    return build_daily_panel(long, rules)


@pytest.fixture(scope="module")
def full_panel() -> pd.DataFrame:
    if not PANEL_PATH.exists():
        pytest.skip("尚未產生 data/processed/daily_panel.parquet")
    return pd.read_parquet(PANEL_PATH)


# ---------------------------------------------------------------------------
# 面板結構
# ---------------------------------------------------------------------------
def test_one_row_per_day(panel2024: pd.DataFrame) -> None:
    d = panel2024["date"]
    assert d.is_unique and d.is_monotonic_increasing
    assert (d.diff().dropna() == pd.Timedelta(days=1)).all()
    assert d.min() == pd.Timestamp("2024-03-21") and d.max() == pd.Timestamp("2024-06-26")


def test_no_trade_days_filled(panel2024: pd.DataFrame) -> None:
    nt = panel2024.loc[panel2024["no_trade"]]
    assert len(nt) == len(panel2024) - 57
    assert (nt["total_supply_kg"] == 0).all()
    assert nt["avg_price_donggang"].isna().all()


def test_total_supply_fills_missing_markets_with_zero(panel2024: pd.DataFrame) -> None:
    assert (panel2024["volume_kg_suao"] == 0).all() and (panel2024["volume_kg_xingang"] == 0).all()
    assert np.allclose(panel2024["total_supply_kg"], panel2024["volume_kg_donggang"])
    assert panel2024["total_supply_kg"].sum() / 1000 == pytest.approx(1164, rel=0.01)


def test_first_tuna_flag(panel2024: pd.DataFrame) -> None:
    ft = panel2024.loc[panel2024["is_first_tuna"], "date"]
    assert pd.Timestamp("2024-04-21") in set(ft)
    assert (panel2024.loc[panel2024["is_first_tuna"], "avg_price_all"].dropna() > 3000).all()
    # 第一鮪日以外，平均價都不超過門檻
    assert (panel2024.loc[~panel2024["is_first_tuna"], "avg_price_all"].dropna() <= 3000).all()


def test_season_and_quota(panel2024: pd.DataFrame) -> None:
    assert panel2024["season_day"].iloc[0] == 0
    assert panel2024["cum_supply_kg"].is_monotonic_increasing
    # 2024 沒有國內配額資料 → 用國際配額 1,965 噸
    assert (panel2024["quota_basis"] == "international").all()
    last = panel2024.iloc[-1]
    assert last["quota_used_ratio"] == pytest.approx(last["cum_supply_kg"] / 1_965_000)
    assert panel2024.loc[panel2024["date"] >= "2024-06-12", "after_ban"].all()
    assert not panel2024.loc[panel2024["date"] < "2024-06-12", "after_ban"].any()


def test_avg_fish_weight(panel2024: pd.DataFrame) -> None:
    traded = panel2024.loc[~panel2024["no_trade"]]
    assert traded["avg_fish_kg_all"].notna().all()
    assert traded["avg_fish_kg_all"].between(20, 700).all()
    assert traded["n_fish_total"].sum() == 6548
    assert (traded["fish_count_coverage"] == 1).all()


def test_weather_and_remark_flags(panel2024: pd.DataFrame) -> None:
    traded = panel2024.loc[~panel2024["no_trade"]]
    assert traded["is_rain"].sum() == 9
    assert panel2024["remark_holiday"].any()


# ---------------------------------------------------------------------------
# 月相
# ---------------------------------------------------------------------------
def test_moon_features_known_dates() -> None:
    dates = pd.Series(pd.to_datetime(["2024-05-23", "2024-05-08", "2024-09-17", "2024-02-10"]))
    m = moon_features(dates)
    assert m.loc[0, "moon_illum"] > 0.98  # 2024-05-23 滿月
    assert m.loc[1, "moon_illum"] < 0.02  # 2024-05-08 新月
    assert m.loc[2, "lunar_day"] == 15  # 2024 中秋節（農曆八月十五）
    assert m.loc[3, "lunar_day"] == 1  # 2024 春節（農曆正月初一）
    assert m["moon_phase"].between(0, 1).all()


# ---------------------------------------------------------------------------
# 規格第 4 節健全性檢查
# ---------------------------------------------------------------------------
def _sanity_may_2024(panel: pd.DataFrame) -> None:
    d = panel.set_index("date")
    w = d.loc["2024-05-13":"2024-05-25"]
    w = w.loc[~w["no_trade_donggang"]]
    first, peak = w.iloc[0], w.loc[w["volume_kg_donggang"].idxmax()]
    assert first["volume_kg_donggang"] / 1000 == pytest.approx(14, abs=1)
    assert first["avg_price_donggang"] == pytest.approx(537, abs=2)
    assert peak["volume_kg_donggang"] / 1000 == pytest.approx(68, abs=1)
    assert peak["avg_price_donggang"] == pytest.approx(161, abs=2)
    assert w["avg_price_donggang"].iloc[-1] < first["avg_price_donggang"] * 0.3
    assert w["volume_kg_donggang"].corr(w["avg_price_donggang"]) < -0.8


def test_sanity_may_2024_fixture(panel2024: pd.DataFrame) -> None:
    """2024/5/13–5/25 東港：日量約 14 → 68 噸，均價約 537 → 161 元/公斤。"""
    _sanity_may_2024(panel2024)


def test_sanity_may_2024_full_panel(full_panel: pd.DataFrame) -> None:
    _sanity_may_2024(full_panel)


def test_sanity_2026_total_vs_quota(full_panel: pd.DataFrame, rules: dict) -> None:
    """2026 三市場合計約 2,270 噸，與國內配額 2,900 噸同一量級。"""
    s = full_panel.loc[full_panel["season"] == 2026]
    if s.empty:
        pytest.skip("面板沒有 2026 資料")
    total_t = s["total_supply_kg"].sum() / 1000
    assert total_t == pytest.approx(2270, rel=0.05)
    quota_t = rules["seasons"][2026]["domestic_total_quota_t"]
    assert 0.5 < total_t / quota_t < 1.0
    assert (s["quota_basis"] == "domestic").all()


# 規格 3.1 節「已驗證的資料量」：(季, 面板市場鍵, 交易天數, 公噸)
SPEC_VOLUMES = [
    (2011, "donggang", 60, 192),
    (2016, "donggang", 59, 221),
    (2021, "donggang", 65, 831),
    (2024, "donggang", 57, 1164),
    (2026, "donggang", 80, 1322),
    (2026, "suao", 75, 841),
    (2026, "xingang", 44, 110),
]


@pytest.mark.parametrize(("season", "key", "days", "tonnes"), SPEC_VOLUMES)
def test_spec_volumes(full_panel: pd.DataFrame, season: int, key: str, days: int, tonnes: float) -> None:
    s = full_panel.loc[full_panel["season"] == season]
    if s.empty:
        pytest.skip(f"面板沒有 {season} 資料")
    # 面板只收 3 到 8 月，季外零星交易可能讓天數差 1 到 2 天
    assert (~s[f"no_trade_{key}"]).sum() == pytest.approx(days, abs=2)
    assert s[f"volume_kg_{key}"].sum() / 1000 == pytest.approx(tonnes, rel=0.02)
