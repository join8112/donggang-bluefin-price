"""每日面板的衍生特徵：月相、農曆日、季內天數、累計量與配額使用比例、日曆與文字旗標。

所有函式都吃一個「每天一列」的 DataFrame（至少有 ``date`` 欄），回傳加上新欄位的副本。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import ephem
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEASON_RULES_PATH = PROJECT_ROOT / "config" / "season_rules.yaml"

TW_UTC_OFFSET = dt.timedelta(hours=8)
SYNODIC_MONTH_DAYS = 29.530588

# 備註欄關鍵字旗標
REMARK_FLAGS: dict[str, str] = {
    "remark_holiday": r"假日|連假|假期|春節|清明|端午|節日|週休|周休",
    "remark_typhoon": r"颱風",
    "remark_rough_sea": r"風浪|浪大|大浪|海象|東北季風|西南氣流|季風|豪雨",
}


# ---------------------------------------------------------------------------
# 設定檔
# ---------------------------------------------------------------------------
def load_season_rules(path: Path = SEASON_RULES_PATH) -> dict[str, Any]:
    """讀取 ``config/season_rules.yaml``。"""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _season_value(rules: dict[str, Any], year: int, key: str) -> Any:
    return ((rules.get("seasons") or {}).get(year) or {}).get(key)


# ---------------------------------------------------------------------------
# 月相
# ---------------------------------------------------------------------------
def moon_features(dates: pd.Series) -> pd.DataFrame:
    """以台灣時間每日 20:00（夜間作業時段）計算月相。

    Returns:
        DataFrame，欄位：
        - ``moon_illum``：月面照亮比例，0 為新月、1 為滿月。
        - ``moon_phase``：朔望週期位置，0 為新月、0.5 為滿月、接近 1 又回到新月。
        - ``lunar_day``：農曆日（1 到 30），以台灣時間的朔日當作初一。
    """
    illum: list[float] = []
    phase: list[float] = []
    lunar: list[int] = []
    for d in pd.to_datetime(dates):
        # 台灣時間 20:00 = UTC 12:00
        when_utc = dt.datetime(d.year, d.month, d.day, 12, 0)
        moon = ephem.Moon(when_utc)
        illum.append(float(moon.moon_phase))

        prev_new = ephem.previous_new_moon(when_utc).datetime()
        age_days = (when_utc - prev_new).total_seconds() / 86400
        phase.append(age_days / SYNODIC_MONTH_DAYS)

        # 農曆日：今天（台灣日期）減去朔日所在的台灣日期，再加 1
        end_of_day_utc = dt.datetime(d.year, d.month, d.day) + dt.timedelta(days=1) - TW_UTC_OFFSET
        new_moon_tw_date = (ephem.previous_new_moon(end_of_day_utc).datetime() + TW_UTC_OFFSET).date()
        lunar.append((d.date() - new_moon_tw_date).days + 1)

    return pd.DataFrame(
        {"moon_illum": illum, "moon_phase": phase, "lunar_day": lunar},
        index=dates.index,
    )


# ---------------------------------------------------------------------------
# 漁季、累計與配額
# ---------------------------------------------------------------------------
def add_season_features(panel: pd.DataFrame, rules: dict[str, Any]) -> pd.DataFrame:
    """加上季內天數、季內累計量、配額使用比例與停捕旗標。

    需要欄位：``date``、``season``、``total_supply_kg``。

    - ``season_day``：距該季第一個交易日的天數（第一個交易日為 0）。
    - ``cum_supply_kg``：季內累計量（含當天）。
    - ``quota_used_ratio_domestic``：累計量 ÷ 國內總配額。
    - ``quota_used_ratio_intl``：累計量 ÷ WCPFC 國際配額。
    - ``quota_used_ratio``：有國內配額用國內，否則用國際；來源記在 ``quota_basis``。
    - ``after_ban``：日期在 ``ban_date`` 當天或之後。
    """
    out = panel.copy()
    first_trade = out.loc[out["total_supply_kg"] > 0].groupby("season")["date"].min()
    out["season_day"] = (out["date"] - out["season"].map(first_trade)).dt.days
    out["cum_supply_kg"] = out.groupby("season")["total_supply_kg"].cumsum()

    intl = rules.get("international_quota_t") or {}
    years = out["season"]
    dom_t = years.map(lambda y: _season_value(rules, y, "domestic_total_quota_t"))
    intl_t = years.map(lambda y: intl.get(y))
    dom_kg = pd.to_numeric(dom_t, errors="coerce") * 1000
    intl_kg = pd.to_numeric(intl_t, errors="coerce") * 1000

    out["quota_used_ratio_domestic"] = out["cum_supply_kg"] / dom_kg
    out["quota_used_ratio_intl"] = out["cum_supply_kg"] / intl_kg
    out["quota_used_ratio"] = out["quota_used_ratio_domestic"].fillna(out["quota_used_ratio_intl"])
    out["quota_basis"] = np.where(
        dom_kg.notna(), "domestic", np.where(intl_kg.notna(), "international", None)
    )

    ban = years.map(lambda y: _season_value(rules, y, "ban_date"))
    ban_ts = pd.to_datetime(ban, errors="coerce")
    out["after_ban"] = (out["date"] >= ban_ts).fillna(False).astype(bool)
    return out


# ---------------------------------------------------------------------------
# 日曆與文字
# ---------------------------------------------------------------------------
def add_calendar_features(panel: pd.DataFrame) -> pd.DataFrame:
    """星期幾（0 為週一）、週末、月份。"""
    out = panel.copy()
    out["dow"] = out["date"].dt.day_of_week
    out["is_weekend"] = out["dow"] >= 5
    out["month"] = out["date"].dt.month
    return out


def add_weather_flags(panel: pd.DataFrame, weather_col: str = "weather") -> pd.DataFrame:
    """efish 天氣欄（晴天、陰天、雨天…）轉成 ``is_rain``、``is_cloudy`` 旗標；缺值保持缺值。"""
    out = panel.copy()
    w = out[weather_col]
    out["is_rain"] = w.str.contains("雨", na=False).where(w.notna())
    out["is_cloudy"] = w.str.contains("陰", na=False).where(w.notna())
    return out


def add_remark_flags(panel: pd.DataFrame, remark_col: str = "remark") -> pd.DataFrame:
    """備註欄關鍵字旗標：假日、颱風、風浪。"""
    out = panel.copy()
    text = out[remark_col].fillna("")
    for col, pattern in REMARK_FLAGS.items():
        out[col] = text.str.contains(pattern, regex=True)
    return out


def add_moon_features(panel: pd.DataFrame) -> pd.DataFrame:
    """把 :func:`moon_features` 的欄位接到面板上。"""
    out = panel.copy()
    return pd.concat([out, moon_features(out["date"])], axis=1)


def add_all_features(panel: pd.DataFrame, rules: dict[str, Any]) -> pd.DataFrame:
    """依序加上所有特徵。"""
    out = add_season_features(panel, rules)
    out = add_calendar_features(out)
    out = add_weather_flags(out)
    out = add_remark_flags(out)
    return add_moon_features(out)

