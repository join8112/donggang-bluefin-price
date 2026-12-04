"""備註欄尾數解析與平均魚重。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
    assert d.loc["2024-05-24", "n_fish"] == 366  # 「366尾續創今年新高量68403公斤」或累計相減
    assert d.loc["2024-04-21", "n_fish"] == 1  # 第一鮪日，備註只寫累計
    assert d.loc["2024-06-19", "n_fish"] == 104  # 原文公斤數筆誤，改用累計
    assert d.loc["2024-05-13", "avg_fish_kg"] == pytest.approx(14414 / 76)


# ---------------------------------------------------------------------------
# 其他年代、其他市場的寫法
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "vol", "expected"),
    [
        ("今天有兩尾黑鮪上市各是      203x1750元、142x1000元平均價格1441元", 345, 2),
        ("今天有六尾黑鮪上市成交量1.26噸平均價格是1293元累計至今共14尾", 1269, 6),
        ("黑鮪魚3尾。", 435, 3),
        ("鮪魚類：黑鮪魚拍賣22尾、加工用黑鮪魚拍賣0尾、黃鰭鮪拍賣14尾", 3258, 22),
        ("本港4/27捕獲第一尾黑鮪200公斤，本日上市2尾黑鮪魚以242公斤450元得標最高價", 466, 2),
        ("本日黑鮪佔大宗較前多22尾上市36尾上價 790元平均 584元", 6917, 36),
        ("上市黑鮪有四尾重 924公斤迄今總計捕獲30尾重6994公斤", 924, 4),
    ],
)
def test_other_formats(text: str, vol: float, expected: int) -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2010-05-01")], "volume_kg": [vol], "remark": [text]})
    assert extract_fish_counts(df).loc[0, "n_fish"] == expected


def test_lone_comma_does_not_crash() -> None:
    # 蘇澳 2018-06-23「拍賣1尾,黑鮪魚…」曾讓舊版把單獨的逗號當成公斤數而中斷
    assert daily_count_from_pairs("拍賣1尾,黑鮪魚肉質佳", 200) is None


def test_cumulative_with_thousands_and_processing_grade() -> None:
    text = "年度黑鮪魚總計：5,200尾／841,263公斤／215,575,075；加工用黑鮪魚總計：53尾／8,469公斤／659,745元。"
    assert fresh_cumulative(text) == (5200, 841263.0)


def test_first_fish_ordinal_not_a_count() -> None:
    # 「第一尾」是序數，不是當日尾數
    df = pd.DataFrame(
        {"date": [pd.Timestamp("2020-05-12")], "volume_kg": [1587.0], "remark": ["本港4/27捕獲第一尾黑鮪200公斤"]}
    )
    assert np.isnan(extract_fish_counts(df).loc[0, "n_fish"])


INTERIM = Path(__file__).resolve().parents[1] / "data" / "interim" / "efish"

# 備註寫法規律、季末累計可信的市場與年份：解析出的尾數合計應與季末累計相差 2% 以內
CUM_CHECK = [("F916", y) for y in range(2003, 2027) if y != 2018] + [
    ("F270", y) for y in (2002, 2005, 2008, 2009, 2010, 2013, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026)
] + [("F936", y) for y in range(2020, 2027)]


@pytest.mark.parametrize(("market", "year"), CUM_CHECK)
def test_season_total_matches_cumulative(market: str, year: int) -> None:
    path = INTERIM / f"{market}_2114_{year}.csv"
    if not path.exists():
        pytest.skip(f"沒有 {path.name}")
    d = pd.read_csv(path, parse_dates=["date"])
    d = extract_fish_counts(d[["date", "volume_kg", "remark"]])
    d = d.loc[d["date"].dt.month.between(3, 8)]
    # 新港量小，容許差 3 尾
    assert d["n_fish"].sum() == pytest.approx(d["cum_fish"].max(), rel=0.02, abs=3)
