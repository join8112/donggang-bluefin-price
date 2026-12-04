"""從 efish 備註欄解析黑鮪當日上市尾數，計算平均魚重。

efish 的東港備註是市場人員寫的文字，常見寫法如::

    黑鮪上市9尾1872公斤，...，累計15尾3302公斤
    今天只有25尾黑鮪上市量減6噸，...，累計403尾86884公斤
    凍黑鮪上市3尾446公斤，累計48尾6553公斤      ← 冷凍黑鮪，要排除

解析策略（依序嘗試，取第一個成功者）：

1. ``daily``：找「N尾 M公斤」的配對，且 M 與當天交易量相差 3% 以內
   （用交易量比對，可自然排除冷凍黑鮪和累計數字）。
2. ``cumulative``：用季內「累計N尾」和前一個交易日的累計尾數相減。
   同一則備註可能有冰鮮與冷凍兩組累計，取尾數最大者（冰鮮）。
   若累計公斤數也有寫，要求公斤差與當天交易量相差 5% 以內。
3. ``single``：交易量不超過 700 公斤，且備註提到「一尾」，視為 1 尾。

平均魚重 = 交易量 ÷ 尾數；落在 20 到 700 公斤以外的值視為解析錯誤，記為缺值。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

CN_NUM: dict[str, int] = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5}

_NUM = r"(\d+|[一二兩三四五])"
PAIR_RE = re.compile(_NUM + r"尾\s*([\d,]+(?:\.\d+)?)\s*(公斤|噸)?")
CUM_RE = re.compile(r"累計\s*(\d+)\s*尾\s*(?:([\d,]+)\s*公斤)?")

MIN_FISH_KG, MAX_FISH_KG = 20.0, 700.0
PAIR_TOL, CUM_TOL = 0.03, 0.05
SINGLE_MAX_KG = 700.0


def _int(tok: str) -> int:
    return CN_NUM[tok] if tok in CN_NUM else int(tok)


def _kg(value: str, unit: str | None) -> float:
    v = float(value.replace(",", ""))
    # 「5701噸」這類筆誤：數字已經是公斤量級，就不換算
    return v * 1000 if unit == "噸" and v < 1000 else v


def _close(a: float, b: float, tol: float) -> bool:
    return b > 0 and abs(a - b) / b <= tol


def daily_count_from_pairs(remark: str, volume_kg: float) -> int | None:
    """策略 1：找出與當天交易量吻合的「N尾 M公斤」配對。"""
    for m in PAIR_RE.finditer(remark):
        if remark[max(0, m.start() - 2) : m.start()] == "累計":
            continue
        if _close(_kg(m.group(2), m.group(3)), volume_kg, PAIR_TOL):
            return _int(m.group(1))
    return None


def fresh_cumulative(remark: str) -> tuple[int, float] | None:
    """取備註中冰鮮黑鮪的季內累計（尾數, 公斤）；沒有則回傳 None。"""
    cands = [
        (int(m.group(1)), float(m.group(2).replace(",", "")) if m.group(2) else np.nan)
        for m in CUM_RE.finditer(remark)
    ]
    return max(cands, key=lambda c: c[0]) if cands else None


def extract_fish_counts(df: pd.DataFrame) -> pd.DataFrame:
    """為單一市場、單一年度的 efish 資料加上尾數與平均魚重欄位。

    Args:
        df: 含 ``date``、``volume_kg``、``remark`` 欄位，依日期排序。

    Returns:
        原資料加上 ``n_fish``、``n_fish_source``、``cum_fish``、``avg_fish_kg``。
    """
    out = df.copy()
    n_fish: list[float] = []
    source: list[str | None] = []
    cum_fish: list[float] = []
    prev_cum: tuple[int, float] | None = None
    prev_year: int | None = None

    for date, vol, remark in zip(out["date"], out["volume_kg"], out["remark"]):
        text = remark if isinstance(remark, str) else ""
        year = pd.Timestamp(date).year
        if year != prev_year:
            prev_cum, prev_year = None, year

        cum = fresh_cumulative(text)
        n: int | None = None
        src: str | None = None

        n = daily_count_from_pairs(text, vol) if vol > 0 else None
        if n is not None:
            src = "daily"
        elif cum is not None and prev_cum is not None and cum[0] > prev_cum[0]:
            diff_kg = cum[1] - prev_cum[1]
            if np.isnan(diff_kg) or _close(diff_kg, vol, CUM_TOL):
                n, src = cum[0] - prev_cum[0], "cumulative"
        if n is None and 0 < vol <= SINGLE_MAX_KG and "一尾" in text:
            n, src = 1, "single"

        n_fish.append(float(n) if n is not None else np.nan)
        source.append(src)
        cum_fish.append(float(cum[0]) if cum is not None else np.nan)
        if cum is not None:
            prev_cum = cum

    out["n_fish"] = n_fish
    out["n_fish_source"] = source
    out["cum_fish"] = cum_fish
    avg = out["volume_kg"] / out["n_fish"]
    out["avg_fish_kg"] = avg.where(avg.between(MIN_FISH_KG, MAX_FISH_KG))
    return out
