"""備註欄尾數解析與平均魚重。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bluefin.fetch_efish import parse_efish_html
from bluefin.remarks import daily_count_from_pairs, extract_fish_counts, fresh_cumulative

FIXTURE = Path(__file__).parent / "fixtures" / "F916_2114_2024.html"


@pytest.fixture(scope="module")
def fish() -> pd.DataFrame:
    return extract_fish_counts(parse_efish_html(FIXTURE.read_text(encoding="utf-8")))


def test_pair_matches_volume() -> None:
    assert daily_count_from_pairs("黑鮪上市9尾1872公斤，累計15尾3302公斤", 1872) == 9
    assert daily_count_from_pairs("黑鮪上市量135尾25,153公斤", 25153) == 135
    assert daily_count_from_pairs("黑鮪上市178尾33噸較昨天銳減", 33003) == 178
    assert daily_count_from_pairs("黑鮪只有上市29尾5701噸", 5701) == 29  # 原文單位筆誤


def test_frozen_and_cumulative_ignored() -> None:
    text = "上市366尾續創今年新高，累計2530尾485956公斤，凍黑鮪上市2尾311公斤，累計13尾1556公斤"
    assert daily_count_from_pairs(text, 68403) is None
    assert fresh_cumulative(text) == (2530, 485956.0)


def test_every_day_parsed(fish: pd.DataFrame) -> None:
    assert fish["n_fish"].notna().all()
    assert fish["avg_fish_kg"].notna().all()


def test_total_matches_season_cumulative(fish: pd.DataFrame) -> None:
    # 6/26 備註：累計 6548 尾 1,164,135 公斤
    assert fish["n_fish"].sum() == 6548
    assert fish["cum_fish"].max() == 6548


def test_known_days(fish: pd.DataFrame) -> None:
    d = fish.set_index("date")
    assert d.loc["2024-05-24", "n_fish"] == 366  # 只能由累計相減得到
    assert d.loc["2024-05-24", "n_fish_source"] == "cumulative"
    assert d.loc["2024-06-19", "n_fish"] == 104  # 原文公斤數筆誤，改用累計
    assert d.loc["2024-05-13", "avg_fish_kg"] == pytest.approx(14414 / 76)
