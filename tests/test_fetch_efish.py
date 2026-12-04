"""efish 解析與第 4 節健全性檢查（2024 年東港）。"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bluefin.fetch_efish import (
    RAW_DIR,
    build_payload,
    date_to_roc,
    parse_efish_html,
    roc_to_date,
)

FIXTURE = Path(__file__).parent / "fixtures" / "F916_2114_2024.html"


@pytest.fixture(scope="module")
def dg2024() -> pd.DataFrame:
    """2024 東港黑鮪資料：有完整原始檔就用原始檔，否則用測試 fixture。"""
    raw = RAW_DIR / "F916_2114_2024.html"
    src = raw if raw.exists() else FIXTURE
    return parse_efish_html(src.read_text(encoding="utf-8"))


def test_roc_date_roundtrip() -> None:
    assert roc_to_date("115.4.1") == dt.date(2026, 4, 1)
    assert roc_to_date("113.12.31") == dt.date(2024, 12, 31)
    assert date_to_roc(dt.date(2026, 7, 10)) == "115.7.10"
    with pytest.raises(ValueError):
        roc_to_date("2024-05-01")


def test_payload() -> None:
    p = build_payload("F916", "2114", dt.date(2026, 4, 1), dt.date(2026, 7, 10))
    assert p["dateStrl"] == "115.4.1" and p["dateStrt"] == "115.7.10"
    assert p["market"] == p["marketStr"] == "F916"
    assert p["pid"] == "2114" and p["calendarType"] == "tw" and p["keyword"] == ""


def test_parse_shape(dg2024: pd.DataFrame) -> None:
    # 規格第 3.1 節：2024 東港 57 個交易日、約 1,164 噸
    assert len(dg2024) == 57
    assert dg2024["volume_kg"].sum() / 1000 == pytest.approx(1164, rel=0.01)
    assert dg2024["date"].is_monotonic_increasing
    assert dg2024["date"].dt.year.eq(2024).all()


def test_zero_high_low_is_missing(dg2024: pd.DataFrame) -> None:
    row = dg2024.set_index("date").loc["2024-03-21"]
    assert np.isnan(row["price_high"]) and np.isnan(row["price_low"])
    assert row["price_mid"] == 800.0


def test_thousands_separator(dg2024: pd.DataFrame) -> None:
    row = dg2024.set_index("date").loc["2024-04-21"]
    assert row["avg_price"] == 10300.0  # 第一鮪日，價格含千分位逗號


def test_sanity_may_2024(dg2024: pd.DataFrame) -> None:
    """2024/5/13–5/25：日量約 14 噸 → 約 68 噸，均價約 537 → 約 161 元/公斤。"""
    d = dg2024.set_index("date")
    start, peak = d.loc["2024-05-13"], d.loc["2024-05-24"]
    assert start["volume_kg"] / 1000 == pytest.approx(14, abs=1)
    assert start["avg_price"] == pytest.approx(537, abs=2)
    assert peak["volume_kg"] / 1000 == pytest.approx(68, abs=1)
    assert peak["avg_price"] == pytest.approx(161, abs=2)

    window = d.loc["2024-05-13":"2024-05-25"]
    # 趨勢：量與價呈強烈負相關
    assert window["volume_kg"].corr(window["avg_price"]) < -0.8
    assert window["avg_price"].iloc[-1] < window["avg_price"].iloc[0] * 0.3
