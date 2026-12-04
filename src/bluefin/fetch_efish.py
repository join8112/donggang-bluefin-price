"""抓取並解析漁業署「漁產品批發市場交易行情站」的多日行情。

資料來源頁面：「指定市場指定品種行情（多日）」
https://efish.fa.gov.tw/efish/statistics/daymultidayonemarketonefish.htm

一次查詢「一年 × 一個市場 × 一個品種」，原始 HTML 存到
``data/raw/efish/{market}_{pid}_{year}.html``，解析結果存到
``data/interim/efish/{market}_{pid}_{year}.csv``。

用法::

    python -m bluefin.fetch_efish --years 2024 --markets F916 --pids 2114
    python -m bluefin.fetch_efish --years 2011-2026 --markets F916 F270 F936
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from bluefin.remarks import extract_fish_counts

logger = logging.getLogger(__name__)

EFISH_URL = "https://efish.fa.gov.tw/efish/statistics/daymultidayonemarketonefish.htm"

MARKETS: dict[str, str] = {"F916": "東港", "F270": "蘇澳", "F936": "新港"}
SPECIES: dict[str, str] = {"2114": "太平洋黑鮪", "2116": "太平洋黑鮪肉"}

ROC_DATE_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
ROC_OFFSET = 1911

COLUMNS: list[str] = [
    "date",
    "price_high",
    "price_mid",
    "price_low",
    "volume_kg",
    "avg_price",
    "weather",
    "remark",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "efish"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim" / "efish"

# 一般性的瀏覽器識別字串，不帶任何個人資訊
DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (research data collection; low-frequency)",
    "Referer": EFISH_URL,
}


# ---------------------------------------------------------------------------
# 日期轉換
# ---------------------------------------------------------------------------
def roc_to_date(roc: str) -> dt.date:
    """民國日期字串轉西元日期，例如 ``"115.4.1"`` → ``date(2026, 4, 1)``。"""
    m = ROC_DATE_RE.match(roc.strip())
    if m is None:
        raise ValueError(f"不是民國日期格式：{roc!r}")
    y, mo, d = (int(x) for x in m.groups())
    return dt.date(y + ROC_OFFSET, mo, d)


def date_to_roc(d: dt.date) -> str:
    """西元日期轉 efish 查詢用的民國日期字串（不補零），例如 ``"115.4.1"``。"""
    return f"{d.year - ROC_OFFSET}.{d.month}.{d.day}"


# ---------------------------------------------------------------------------
# 抓取
# ---------------------------------------------------------------------------
def build_payload(market: str, pid: str, start: dt.date, end: dt.date) -> dict[str, str]:
    """組出 efish 多日行情查詢的 POST 參數。"""
    return {
        "dateStrl": date_to_roc(start),
        "dateStrt": date_to_roc(end),
        "calendarType": "tw",
        "pid": pid,
        "market": market,
        "marketStr": market,
        "keyword": "",
    }


def raw_path(market: str, pid: str, year: int, raw_dir: Path = RAW_DIR) -> Path:
    """原始 HTML 的存放路徑。"""
    return raw_dir / f"{market}_{pid}_{year}.html"


def fetch_year(
    market: str,
    pid: str,
    year: int,
    *,
    session: requests.Session | None = None,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    timeout: float = 60.0,
) -> tuple[Path, bool]:
    """抓取某市場、某品種一整年的行情 HTML 並存檔。

    已存在的檔案不重抓，但當年度（資料可能還在更新）一律重抓。

    Returns:
        (檔案路徑, 是否真的送出了網路請求)
    """
    path = raw_path(market, pid, year, raw_dir)
    is_current_year = year >= dt.date.today().year
    if path.exists() and not force and not is_current_year:
        logger.info("已有 %s，略過", path.name)
        return path, False

    sess = session or requests.Session()
    payload = build_payload(market, pid, dt.date(year, 1, 1), dt.date(year, 12, 31))
    resp = sess.post(EFISH_URL, data=payload, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.encoding or "utf-8"
    if "listTable" not in resp.text:
        raise RuntimeError(f"{market} {pid} {year}：回應中找不到資料表，可能被擋或頁面改版")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text, encoding="utf-8")
    logger.info("已存 %s（%d bytes）", path.name, len(resp.text))
    return path, True


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def _to_number(text: str) -> float:
    """去掉千分位逗號轉成數字；空字串回傳 NaN。"""
    t = text.replace(",", "").strip()
    return float(t) if t else np.nan


def parse_efish_html(html: str) -> pd.DataFrame:
    """解析 efish 多日行情頁面，回傳每日一列的 DataFrame。

    欄位：date, price_high, price_mid, price_low, volume_kg, avg_price, weather, remark。

    - 資料列以第一欄符合民國日期（``\\d+.\\d+.\\d+``）判定。
    - 上價、下價為 0 代表當天只有單一成交價，記為缺值。
    - 備註欄畫面上會截斷，完整內容取自隱藏的 ``<input value=...>``。
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id="listTable") or soup
    records: list[dict[str, object]] = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 7:
            continue
        first = tds[0].get_text(strip=True)
        if not ROC_DATE_RE.match(first):
            continue
        remark = ""
        if len(tds) >= 8:
            hidden = tds[7].find("input")
            remark = (hidden.get("value") if hidden else None) or tds[7].get_text(" ", strip=True)
        records.append(
            {
                "date": pd.Timestamp(roc_to_date(first)),
                "price_high": _to_number(tds[1].get_text()),
                "price_mid": _to_number(tds[2].get_text()),
                "price_low": _to_number(tds[3].get_text()),
                "volume_kg": _to_number(tds[4].get_text()),
                "avg_price": _to_number(tds[5].get_text()),
                "weather": tds[6].get_text(strip=True) or None,
                "remark": remark.strip() or None,
            }
        )

    df = pd.DataFrame.from_records(records, columns=COLUMNS)
    for col in ("price_high", "price_low"):
        df.loc[df[col] == 0, col] = np.nan
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def parse_file(path: Path, market: str, pid: str) -> pd.DataFrame:
    """解析一個原始 HTML 檔，加上市場與品種欄位，以及備註解析出的尾數與平均魚重。"""
    df = extract_fish_counts(parse_efish_html(path.read_text(encoding="utf-8")))
    df.insert(1, "market", market)
    df.insert(2, "pid", pid)
    return df


# ---------------------------------------------------------------------------
# 批次執行
# ---------------------------------------------------------------------------
def _parse_years(spec: list[str]) -> list[int]:
    """把 ``["2011-2013", "2024"]`` 展開成年份清單。"""
    years: list[int] = []
    for s in spec:
        if "-" in s:
            a, b = (int(x) for x in s.split("-"))
            years.extend(range(a, b + 1))
        else:
            years.append(int(s))
    return sorted(set(years))


def run(
    years: list[int],
    markets: list[str],
    pids: list[str],
    *,
    force: bool = False,
    delay: tuple[float, float] = (2.0, 3.0),
) -> pd.DataFrame:
    """依序抓取、解析並存檔，每次真正送出請求後間隔 2 到 3 秒。"""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    frames: list[pd.DataFrame] = []
    for pid in pids:
        for market in markets:
            for year in years:
                path, requested = fetch_year(market, pid, year, session=session, force=force)
                df = parse_file(path, market, pid)
                df.to_csv(INTERIM_DIR / f"{market}_{pid}_{year}.csv", index=False)
                logger.info(
                    "%s %s %d：%d 個交易日，合計 %.1f 公噸",
                    MARKETS.get(market, market),
                    SPECIES.get(pid, pid),
                    year,
                    len(df),
                    df["volume_kg"].sum() / 1000,
                )
                frames.append(df)
                if requested:
                    time.sleep(random.uniform(*delay))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def main(argv: list[str] | None = None) -> None:
    """命令列進入點。"""
    p = argparse.ArgumentParser(description="抓取 efish 黑鮪多日行情")
    p.add_argument("--years", nargs="+", default=["2024"], help="例如 2024 或 2011-2026")
    p.add_argument("--markets", nargs="+", default=["F916"])
    p.add_argument("--pids", nargs="+", default=["2114"])
    p.add_argument("--force", action="store_true", help="已抓過的年份也重抓")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(_parse_years(args.years), args.markets, args.pids, force=args.force)


if __name__ == "__main__":
    main()
