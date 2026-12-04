"""第 3 到 5 階段的圖。樣式沿用 :mod:`bluefin.eda`。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bluefin.eda import BLUE, INK, INK_2, ORANGE

MODEL_COLORS = {"naive": "#9c9c9c", "ma5": "#00b894", "ma7": "#9c9c9c", "last_year": "#00b894",
                "ols": BLUE, "negbin": BLUE, "lgbm": ORANGE}  # fmt: skip
MODEL_LABELS = {"naive": "前一交易日價格", "ma5": "前 5 交易日平均", "ols": "OLS", "lgbm": "LightGBM",
                "ma7": "前 7 天平均", "last_year": "去年同期", "negbin": "兩段式負二項"}  # fmt: skip


def plot_elasticities(ols: pd.DataFrame, iv: pd.DataFrame) -> plt.Figure:
    """β 與 95% 信賴區間：OLS 各設定與 2SLS 各組合。"""
    rows = [(name, r["beta"], r["lo"], r["hi"], "OLS") for name, r in ols.iterrows()]
    rows += [
        (f"2SLS {r['工具變數']}（{r['期間']}，F={r['first_stage_F']:.0f}）", r["beta"], r["lo"], r["hi"], "2SLS")
        for _, r in iv.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.2))
    for i, (label, b, lo, hi, kind) in enumerate(rows[::-1]):
        color = BLUE if kind == "OLS" else ORANGE
        ax.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="o", color=color, markersize=5, capsize=3)
        ax.text(hi + 0.02, i, f"{b:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=9)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_xlabel("β：log 東港均價對 log 全市場供給的彈性（95% 信賴區間）")
    ax.set_title("價格彈性估計：OLS（藍）與 2SLS（橘）", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_backtest_by_season(bt: pd.DataFrame, metric: str, ylabel: str, title: str) -> plt.Figure:
    """各模型逐季的誤差。"""
    wide = bt.pivot(index="season", columns="model", values=metric)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m in wide.columns:
        lw = 2.0 if m in ("ols", "lgbm", "negbin") else 1.2
        ls = "--" if m in ("naive", "ma7", "ma5", "last_year") else "-"
        ax.plot(wide.index, wide[m], color=MODEL_COLORS.get(m, INK), linewidth=lw, linestyle=ls, marker="o",
                markersize=3.5, label=MODEL_LABELS.get(m, m))  # fmt: skip
    ax.set_xlabel("測試漁季（用之前所有季訓練）")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    ax.set_xticks(wide.index[::2])
    fig.tight_layout()
    return fig


def plot_supply_fan(dates: pd.Series, y: np.ndarray, q: np.ndarray, title: str) -> plt.Figure:
    """上岸量預測區間（10% 到 90%）與實際值。"""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(dates, q[:, 0] / 1000, q[:, 2] / 1000, color=BLUE, alpha=0.18, linewidth=0,
                    label="10%–90% 預測區間")  # fmt: skip
    ax.plot(dates, q[:, 1] / 1000, color=BLUE, linewidth=1.6, label="中位數預測")
    ax.plot(dates, y / 1000, color=INK, linewidth=0, marker="o", markersize=3, label="實際")
    ax.set_ylabel("三市場合計日交易量（噸）")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_allocation(path: pd.DataFrame, title: str) -> plt.Figure:
    """反事實：實際與最佳上岸安排（上格量、下格價，共用時間軸）。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    w = 0.4
    x = np.arange(len(path))
    ax1.bar(x - w / 2, path["actual_t"], width=w, color="#9c9c9c", label="實際")
    ax1.bar(x + w / 2, path["optimal_t"], width=w, color=BLUE, label="最佳（最多延後 2 個交易日）")
    ax1.set_ylabel("上岸量（噸）")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.plot(x, path["actual_price"], color="#9c9c9c", marker="o", markersize=3, label="實際")
    ax2.plot(x, path["optimal_price"], color=BLUE, marker="o", markersize=3, label="最佳安排下的模型價格")
    ax2.set_ylabel("東港均價（元/公斤）")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    ticks = x[:: max(1, len(x) // 10)]
    ax2.set_xticks(ticks, [pd.Timestamp(path["date"].iloc[i]).strftime("%-m/%-d") for i in ticks])
    ax2.set_xlabel("交易日")
    ax1.set_title(title, loc="left")
    fig.tight_layout()
    return fig
