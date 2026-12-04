"""把 efish 各市場、各年度的解析結果合併成每日面板 ``data/processed/daily_panel.parquet``。

規格第 4 節的清理規則：

1. 民國日期轉西元、千分位、上下價 0 視為缺值（在 :mod:`bluefin.fetch_efish` 處理）。
2. 第一鮪：平均價高於每公斤 3,000 元，或日期等於 ``first_tuna_auction_date``，標記 ``is_first_tuna``。
3. 全市場供給 ``total_supply_kg`` = 東港 + 蘇澳 + 新港；缺資料的市場當天記 0，另保留各市場欄位。
4. 漁季：每年 3 到 8 月；季外的零星交易不進面板（筆數記在 ``panel.attrs``）。
5. 沒有交易的日子補成一列：量為 0、價格為缺值、``no_trade = True``。
6. 交易量單位一律是公斤；尾數只來自備註解析（``n_fish``）。

用法::

    python -m bluefin.clean
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bluefin.features import add_all_features, load_season_rules
from bluefin.fetch_efish import COLUMNS, INTERIM_DIR, MARKETS, RAW_DIR, parse_file
from bluefin.remarks import extract_fish_counts

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "daily_panel.parquet"

PID = "2114"
SEASON_MONTHS = range(3, 9)  # 3 到 8 月
FIRST_TUNA_PRICE_THRESHOLD = 3000.0

# 面板欄位用的市場簡稱
MARKET_KEYS: dict[str, str] = {"F916": "donggang", "F270": "suao", "F936": "xingang"}
MAIN_MARKET = "F916"

PER_MARKET_COLS: list[str] = [
    "volume_kg",
    "avg_price",
    "price_high",
    "price_mid",
    "price_low",
    "n_fish",
    "avg_fish_kg",
    "weather",
    "remark",
]


# ---------------------------------------------------------------------------
# 讀取
# ---------------------------------------------------------------------------
def load_market_data(
    markets: list[str] | None = None,
    pid: str = PID,
    interim_dir: Path = INTERIM_DIR,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """讀取所有已抓取年份的資料（長格式：每市場每交易日一列）。

    優先從原始 HTML 重新解析，沒有原始檔時讀 interim CSV；兩者都用目前的備註解析邏輯重算尾數。
    """
    markets = markets or list(MARKETS)
    frames: list[pd.DataFrame] = []
    for m in markets:
        raws = {p.stem: p for p in sorted(raw_dir.glob(f"{m}_{pid}_*.html"))}
        csvs = {p.stem: p for p in sorted(interim_dir.glob(f"{m}_{pid}_*.csv"))}
        for stem in sorted(set(raws) | set(csvs)):
            if stem in raws:
                df = parse_file(raws[stem], m, pid)
            else:
                df = pd.read_csv(csvs[stem], parse_dates=["date"], dtype={"pid": str})
                # 用目前的解析邏輯重算尾數（CSV 可能是舊版解析的結果）
                base = df[["date", "market", "pid", *COLUMNS[1:]]]
                df = extract_fish_counts(base)
            if not df.empty:
                frames.append(df)
    if not frames:
        raise FileNotFoundError(f"在 {raw_dir} 或 {interim_dir} 找不到任何 {pid} 資料，請先執行 fetch_efish")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 合併成寬格式面板
# ---------------------------------------------------------------------------
def _first_tuna_dates(rules: dict[str, Any]) -> set[pd.Timestamp]:
    out: set[pd.Timestamp] = set()
    for season in (rules.get("seasons") or {}).values():
        d = (season or {}).get("first_tuna_auction_date")
        if d:
            out.add(pd.Timestamp(d))
    return out


def build_daily_panel(
    long: pd.DataFrame,
    rules: dict[str, Any],
    markets: list[str] | None = None,
) -> pd.DataFrame:
    """長格式 efish 資料 → 每日一列的面板，含三個市場的量價與所有特徵。

    Args:
        long: :func:`load_market_data` 的輸出（欄位含 ``date``、``market`` 與 ``PER_MARKET_COLS``）。
        rules: :func:`bluefin.features.load_season_rules` 的輸出。
        markets: 要放進面板的市場；預設三個生產地市場。即使某市場沒有資料，也會建出全 0 欄位。
    """
    markets = markets or list(MARKET_KEYS)
    long = long.loc[long["market"].isin(markets)].copy()
    long["date"] = pd.to_datetime(long["date"])

    in_season = long["date"].dt.month.isin(SEASON_MONTHS)
    off = long.loc[~in_season & (long["volume_kg"] > 0)]
    if len(off):
        logger.info("季外交易 %d 筆（%.1f 公噸）不納入面板", len(off), off["volume_kg"].sum() / 1000)
    long = long.loc[in_season]

    # 每季日期範圍：該季第一個交易日 → 最後一個交易日（三市場合計）
    traded = long.loc[long["volume_kg"] > 0]
    bounds = traded.groupby(traded["date"].dt.year)["date"].agg(["min", "max"])
    dates = pd.DatetimeIndex(
        np.concatenate([pd.date_range(r["min"], r["max"], freq="D").values for _, r in bounds.iterrows()])
    )
    panel = pd.DataFrame({"date": dates})
    panel["season"] = panel["date"].dt.year

    first_tuna_dates = _first_tuna_dates(rules)
    for m in markets:
        key = MARKET_KEYS[m]
        sub = long.loc[long["market"] == m, ["date", *PER_MARKET_COLS]].drop_duplicates("date")
        sub = sub.rename(columns={c: f"{c}_{key}" for c in PER_MARKET_COLS})
        panel = panel.merge(sub, on="date", how="left")
        vol = f"volume_kg_{key}"
        panel[vol] = panel[vol].fillna(0.0)
        panel[f"no_trade_{key}"] = panel[vol] <= 0
        # 沒有交易的日子價格一律缺值（efish 偶爾會有量 0 但有價的列）
        for c in ("avg_price", "price_high", "price_mid", "price_low", "n_fish", "avg_fish_kg"):
            panel.loc[panel[f"no_trade_{key}"], f"{c}_{key}"] = np.nan
        panel[f"is_first_tuna_{key}"] = (
            (panel[f"avg_price_{key}"] > FIRST_TUNA_PRICE_THRESHOLD)
            | (panel["date"].isin(first_tuna_dates) & ~panel[f"no_trade_{key}"])
        )

    keys = [MARKET_KEYS[m] for m in markets]
    vols = panel[[f"volume_kg_{k}" for k in keys]]
    panel["total_supply_kg"] = vols.sum(axis=1)
    panel["no_trade"] = panel["total_supply_kg"] <= 0
    panel["n_markets_traded"] = (vols > 0).sum(axis=1)
    panel["is_first_tuna"] = panel[[f"is_first_tuna_{k}" for k in keys]].any(axis=1)

    # 全市場量加權平均價
    prices = panel[[f"avg_price_{k}" for k in keys]].to_numpy()
    w = np.where(np.isnan(prices), 0.0, vols.to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        panel["avg_price_all"] = np.nansum(np.nan_to_num(prices) * w, axis=1) / w.sum(axis=1)

    # 全市場平均魚重：只用有尾數的市場；涵蓋率另外記錄
    fish = panel[[f"n_fish_{k}" for k in keys]].to_numpy()
    has = ~np.isnan(fish)
    vol_with_fish = np.where(has, vols.to_numpy(), 0.0).sum(axis=1)
    n_total = np.nansum(fish, axis=1)
    panel["n_fish_total"] = np.where(has.any(axis=1), n_total, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        panel["avg_fish_kg_all"] = np.where(n_total > 0, vol_with_fish / n_total, np.nan)
        panel["fish_count_coverage"] = np.where(
            panel["total_supply_kg"] > 0, vol_with_fish / panel["total_supply_kg"], np.nan
        )

    # 天氣、備註以東港為主，東港沒交易時用其他市場補
    main = MARKET_KEYS[MAIN_MARKET] if MAIN_MARKET in markets else keys[0]
    others = [k for k in keys if k != main]
    for col in ("weather", "remark"):
        s = panel[f"{col}_{main}"]
        for k in others:
            s = s.fillna(panel[f"{col}_{k}"])
        panel[col] = s

    panel = add_all_features(panel, rules)
    panel.attrs["off_season_rows"] = int(len(off))
    return panel.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 命令列
# ---------------------------------------------------------------------------
def summarize(panel: pd.DataFrame) -> pd.DataFrame:
    """各季摘要：交易天數、各市場量（公噸）、全市場均價、平均魚重。"""
    keys = [k for k in MARKET_KEYS.values() if f"volume_kg_{k}" in panel]
    g = panel.groupby("season")
    out = pd.DataFrame({"trade_days": g["no_trade"].apply(lambda s: int((~s).sum()))})
    for k in keys:
        out[f"days_{k}"] = g[f"no_trade_{k}"].apply(lambda s: int((~s).sum()))
        out[f"tonnes_{k}"] = g[f"volume_kg_{k}"].sum() / 1000
    out["tonnes_total"] = g["total_supply_kg"].sum() / 1000
    out["fish_total"] = g["n_fish_total"].sum()
    out["avg_fish_kg"] = g.apply(
        lambda d: (d["total_supply_kg"] * d["fish_count_coverage"]).sum() / d["n_fish_total"].sum()
        if d["n_fish_total"].sum() > 0
        else np.nan
    )
    out["fish_count_coverage"] = g.apply(
        lambda d: (d["total_supply_kg"] * d["fish_count_coverage"].fillna(0)).sum() / d["total_supply_kg"].sum()
    )
    return out.round(2)


def main(argv: list[str] | None = None) -> None:
    """建立每日面板並存成 parquet。"""
    p = argparse.ArgumentParser(description="建立黑鮪每日面板")
    p.add_argument("--out", type=Path, default=PANEL_PATH)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    panel = build_daily_panel(load_market_data(), load_season_rules())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out, index=False)
    logger.info("已存 %s：%d 列 × %d 欄", args.out, *panel.shape)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summarize(panel).to_string())


if __name__ == "__main__":
    main()
