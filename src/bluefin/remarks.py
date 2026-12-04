"""從 efish 備註欄解析黑鮪當日上市尾數，計算平均魚重。

備註是各市場人員寫的自由文字，寫法因市場、年代而異，例如::

    黑鮪上市9尾1872公斤，...，累計15尾3302公斤                 （東港近年）
    今天共有兩尾黑鮪上市各是 203x1750元、142x1000元             （東港 2002 前後）
    上市黑鮪有四尾重 924公斤迄今總計捕獲30尾重6994公斤           （蘇澳 2010）
    黑鮪魚拍賣1尾、黃鰭鮪拍賣3尾 ... 年度黑鮪魚總計：1尾          （蘇澳近年）
    本日上市8尾黑鮪魚以190公斤650元得標最高價                    （新港）
    凍黑鮪上市3尾446公斤，累計48尾6553公斤                       ← 冷凍黑鮪，要排除

解析策略（依序嘗試，取第一個成功者，來源記在 ``n_fish_source``）：

1. ``daily``：「N尾 … M公斤／噸」配對，M 與當天交易量相差 3% 以內。
2. ``xlist``：「重量x單價」清單（如 ``203x1750元``），重量合計與交易量相差 3% 以內，尾數為項目數。
3. ``cumulative``：季內累計尾數與「前一個交易日」的累計相減，且累計公斤差與當天交易量相差 5% 以內。
4. ``mention``：黑鮪旁邊直接寫的當日尾數（「黑鮪上市四尾」「本日上市8尾黑鮪魚」「黑鮪魚拍賣1尾」）。
5. ``cumulative_nokg``：同 3，但備註沒有寫累計公斤，無法用量核對。

「第N尾」（第幾尾）、「多／少／增／減N尾」（增減量）與「累計／累積／總計／迄今／至今」後面的尾數不當作當日尾數。
冷凍黑鮪與加工用黑鮪的子句（「凍黑鮪…」「加工用黑鮪…」到下一個標點）會先刪掉。

平均魚重 = 交易量 ÷ 尾數；落在 20 到 700 公斤以外的值視為解析錯誤，尾數與魚重都記為缺值。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_CN_DIGITS: dict[str, int] = {
    "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9,
}  # fmt: skip

_NUM = r"(\d+|[一二兩三四五六七八九十]{1,3})"
_WEIGHT = r"(,*\d[\d,]*(?:\.\d+)?)"
_SEP = r"，,；;。、\n"  # 子句分隔符號

PAIR_RE = re.compile(_NUM + r"\s*尾[^\d" + _SEP + r"]{0,8}?" + _WEIGHT + r"\s*(公斤|kg|KG|噸)")
XLIST_RE = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:公斤)?\s*[xX×＊*]\s*[\d,]+\s*元")
CUM_RE = re.compile(
    r"(?:累計|累積|總計|迄今)[^" + "。；;\n" + r"]{0,14}?(\d[\d,]*)\s*尾"
    r"(?:[^\d。；;\n]{0,8}?([\d,]+)\s*(?:公斤|kg|KG))?"
)
MENTION_RES: list[re.Pattern[str]] = [
    re.compile(r"黑鮪(?:魚)?[^\d" + _SEP + r"]{0,8}?" + _NUM + r"\s*尾"),
    re.compile(_NUM + r"\s*尾\s*(?:全魚)?黑鮪"),
]
# 「上市36尾」這類沒有緊鄰黑鮪的寫法：只在子句（以句號分號分隔）有黑鮪、且沒有其他魚種時採用
GENERIC_MENTION_RE = re.compile(r"(?:上市|拍賣|成交)[^\d" + _SEP + r"]{0,2}?" + _NUM + r"\s*尾")
FROZEN_RE = re.compile(r"(?:凍|加工用)黑鮪[^" + _SEP + r"]*")
OTHER_SPECIES_RE = re.compile(r"黃鰭|大目|長鰭|鰹|旗|鯊|鬼頭刀|鯖|參|署魚|油魚|白肉|蝦|鯛|鰆|魷")
CUM_CONTEXT_RE = re.compile(r"累計|累積|總計|迄今|至今|共計|第$")
CHANGE_PREFIX = "多少增減"  # 「較前多22尾」這類增減量不是當日尾數

MIN_FISH_KG, MAX_FISH_KG = 20.0, 700.0
PAIR_TOL, CUM_TOL = 0.03, 0.05


def _int(tok: str) -> int:
    """阿拉伯數字或一到九十九的中文數字轉整數。"""
    if tok.isdigit():
        return int(tok)
    if "十" in tok:
        tens, _, ones = tok.partition("十")
        return (_CN_DIGITS.get(tens, 1) if tens else 1) * 10 + (_CN_DIGITS.get(ones, 0) if ones else 0)
    return _CN_DIGITS[tok]


def _kg(value: str, unit: str | None) -> float:
    v = float(value.replace(",", ""))
    # 「5701噸」這類筆誤：數字已經是公斤量級，就不換算
    return v * 1000 if unit == "噸" and v < 1000 else v


def _close(a: float, b: float, tol: float) -> bool:
    return b > 0 and abs(a - b) / b <= tol


def _plausible(vol: float, n: int) -> bool:
    return n > 0 and MIN_FISH_KG <= vol / n <= MAX_FISH_KG


def _in_cum_context(text: str, start: int) -> bool:
    """數字前面緊接「第」或增減字，或同一子句前 12 個字內有累計類字眼。"""
    if text[max(0, start - 1) : start] in ("第", *CHANGE_PREFIX):
        return True
    before = re.split("[" + _SEP + "]", text[max(0, start - 12) : start])[-1]
    return bool(CUM_CONTEXT_RE.search(before))


def strip_frozen(remark: str) -> str:
    """刪掉冷凍黑鮪與加工用黑鮪的子句。"""
    return FROZEN_RE.sub("", remark)


def daily_count_from_pairs(remark: str, volume_kg: float) -> int | None:
    """策略 1：找出與當天交易量吻合的「N尾 … M公斤」配對。"""
    for m in PAIR_RE.finditer(strip_frozen(remark)):
        if _in_cum_context(m.string, m.start()):
            continue
        if _close(_kg(m.group(2), m.group(3)), volume_kg, PAIR_TOL):
            return _int(m.group(1))
    return None


def count_from_xlist(remark: str, volume_kg: float) -> int | None:
    """策略 2：「重量x單價」清單，重量合計吻合交易量時回傳項目數。"""
    weights = [float(w) for w in XLIST_RE.findall(strip_frozen(remark))]
    if weights and _close(sum(weights), volume_kg, PAIR_TOL):
        return len(weights)
    return None


def count_from_mention(remark: str) -> int | None:
    """策略 4：黑鮪旁邊直接寫的當日尾數。"""
    text = strip_frozen(remark)
    for pat in MENTION_RES:
        for m in pat.finditer(text):
            num_start = m.start(1)
            if _in_cum_context(text, num_start):
                continue
            # 「黑鮪…N尾」裡如果夾了累計字眼也跳過
            if CUM_CONTEXT_RE.search(text[m.start() : num_start]):
                continue
            return _int(m.group(1))
    for m in GENERIC_MENTION_RE.finditer(text):
        if _in_cum_context(text, m.start(1)):
            continue
        if "黑鮪" in _sentence(text, m.start(), m.end()) and not OTHER_SPECIES_RE.search(
            _sentence(text, m.start(), m.end())
        ):
            return _int(m.group(1))
    return None


def _sentence(text: str, start: int, end: int) -> str:
    """取出 [start, end) 所在的句子（以句號、分號、換行分隔）。"""
    s0 = max(text.rfind(ch, 0, start) for ch in "。；;\n") + 1
    ends = [i for i in (text.find(ch, end) for ch in "。；;\n") if i >= 0]
    return text[s0 : min(ends) if ends else len(text)]


def fresh_cumulative(remark: str) -> tuple[int, float] | None:
    """取備註中冰鮮黑鮪的季內累計（尾數, 公斤）；沒有則回傳 None。

    只採用所在句子（以句號、分號、換行分隔）有提到黑鮪、或沒有提到其他魚種的累計數字；
    同一則備註有多組時取尾數最大者（冰鮮通常多於冷凍）。
    """
    text = strip_frozen(remark)
    cands: list[tuple[int, float]] = []
    for m in CUM_RE.finditer(text):
        sentence = _sentence(text, m.start(), m.end())
        if "黑鮪" not in sentence and OTHER_SPECIES_RE.search(sentence):
            continue
        kg = float(m.group(2).replace(",", "")) if m.group(2) else np.nan
        cands.append((int(m.group(1).replace(",", "")), kg))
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

        cum_n: int | None = None
        cum_kg_ok = False
        if cum is not None and prev_cum is not None and cum[0] > prev_cum[0]:
            diff_kg = cum[1] - prev_cum[1]
            cum_n = cum[0] - prev_cum[0]
            cum_kg_ok = not np.isnan(diff_kg) and _close(diff_kg, vol, CUM_TOL)
            if not np.isnan(diff_kg) and not cum_kg_ok:
                cum_n = None  # 公斤差對不上，累計數字不可信

        candidates = [
            ("daily", lambda: daily_count_from_pairs(text, vol)),
            ("xlist", lambda: count_from_xlist(text, vol)),
            ("cumulative", lambda: cum_n if cum_kg_ok else None),
            ("mention", lambda: count_from_mention(text)),
            ("cumulative_nokg", lambda: cum_n),
        ]
        if vol > 0:
            for name, fn in candidates:
                k = fn()
                if k is not None and _plausible(vol, k):
                    n, src = k, name
                    break

        n_fish.append(float(n) if n is not None else np.nan)
        source.append(src)
        cum_fish.append(float(cum[0]) if cum is not None else np.nan)
        # 只用相鄰交易日的累計相減：沒解析到累計的日子會讓下一天的差分失效
        prev_cum = cum

    out["n_fish"] = n_fish
    out["n_fish_source"] = source
    out["cum_fish"] = cum_fish
    out["avg_fish_kg"] = out["volume_kg"] / out["n_fish"]
    return out
