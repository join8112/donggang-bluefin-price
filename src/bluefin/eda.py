"""第 2 階段探索性分析：彙總表與圖表。

``notebooks/01_eda.ipynb`` 呼叫這裡的函式，圖存到 ``reports/figures/``。
分析期間從 2002 年起（2000、2001 年備註幾乎沒有尾數，作者決定先不使用）。

價格以東港平均價為主（最主要的生產地市場），供給用三市場合計 ``total_supply_kg``；
價格相關的圖都排除第一鮪日與沒有交易的日子。
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "daily_panel.parquet"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

FIRST_SEASON = 2002
PRICE_COL = "avg_price_donggang"

# 顏色（參考調色盤：藍色單色階表示年份，橘色作為第二系列）
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
CRITICAL = "#dc3c3d"
YEAR_CMAP = LinearSegmentedColormap.from_list(
    "years", ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
)
DOW_LABELS = ["一", "二", "三", "四", "五", "六", "日"]


# ---------------------------------------------------------------------------
# 設定與讀取
# ---------------------------------------------------------------------------
def setup_style() -> None:
    """matplotlib 樣式：中文字型、細線、淡格線。"""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    mpl.rcParams.update(
        {
            "font.sans-serif": [
                "Noto Sans CJK TC",
                "Microsoft JhengHei",
                "PingFang TC",
                "WenQuanYi Zen Hei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 1.5,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def load_panel(path: Path = PANEL_PATH, first_season: int = FIRST_SEASON) -> pd.DataFrame:
    """讀每日面板，只留 ``first_season`` 起的漁季，並加上分析用欄位。

    新增欄位：``log_price``（東港平均價取 log）、``log_supply``、``price_ok``
    （有成交價且不是第一鮪日）。
    """
    p = pd.read_parquet(path)
    p = p.loc[p["season"] >= first_season].copy()
    p["price_ok"] = p[PRICE_COL].notna() & ~p["is_first_tuna"] & (p["total_supply_kg"] > 0)
    p["log_price"] = np.log(p[PRICE_COL].where(p["price_ok"]))
    p["log_supply"] = np.log(p["total_supply_kg"].where(p["total_supply_kg"] > 0))
    return p


def save(fig: plt.Figure, name: str, fig_dir: Path = FIG_DIR) -> Path:
    """存圖到 ``reports/figures/{name}.png``。"""
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path)
    return path


# ---------------------------------------------------------------------------
# 彙總表
# ---------------------------------------------------------------------------
def season_table(p: pd.DataFrame) -> pd.DataFrame:
    """各年度：交易天數、總量、量加權平均價、平均魚重，以及兩種簡單斜率。

    - ``elasticity_ols``：log 價格對 log 供給的單變數斜率。
    - ``elasticity_ctrl_day``：同上，但控制季內天數（一次與二次項）。
    兩者都只是描述統計，正式估計留到第 3 階段（M1）。
    """
    rows: list[dict[str, object]] = []
    for season, d in p.groupby("season"):
        traded = d.loc[~d["no_trade"]]
        ok = d.loc[d["price_ok"]]
        w = ok["volume_kg_donggang"]
        fish_vol = (d["total_supply_kg"] * d["fish_count_coverage"]).sum()
        n_fish = d["n_fish_total"].sum()
        slope = slope_ctrl = np.nan
        if len(ok) >= 10:
            slope = np.polyfit(ok["log_supply"], ok["log_price"], 1)[0]
            X = np.column_stack([np.ones(len(ok)), ok["log_supply"], ok["season_day"], ok["season_day"] ** 2])
            slope_ctrl = np.linalg.lstsq(X, ok["log_price"].to_numpy(), rcond=None)[0][1]
        rows.append(
            {
                "season": season,
                "trade_days": len(traded),
                "first_trade": traded["date"].min().date(),
                "last_trade": traded["date"].max().date(),
                "total_t": d["total_supply_kg"].sum() / 1000,
                "donggang_t": d["volume_kg_donggang"].sum() / 1000,
                "donggang_share": d["volume_kg_donggang"].sum() / d["total_supply_kg"].sum(),
                "avg_price_dg": (ok[PRICE_COL] * w).sum() / w.sum(),
                "median_price_dg": ok[PRICE_COL].median(),
                "avg_fish_kg": fish_vol / n_fish if n_fish > 0 else np.nan,
                "peak_day_t": d["total_supply_kg"].max() / 1000,
                "elasticity_ols": slope,
                "elasticity_ctrl_day": slope_ctrl,
            }
        )
    return pd.DataFrame(rows).set_index("season")


# ---------------------------------------------------------------------------
# 圖 1：各季上岸量與價格（上下兩格，共用時間軸）
# ---------------------------------------------------------------------------
def plot_season_series(p: pd.DataFrame, rules: dict, seasons: list[int] | None = None) -> plt.Figure:
    """每季一欄：上格為三市場合計日量（長條），下格為東港平均價（線）。

    用上下兩格取代雙 y 軸，避免兩個刻度互相誤導。
    標記第一鮪日（橘色點，價格不畫進線裡）與停捕日（紅色虛線）。
    """
    seasons = seasons or sorted(p["season"].unique())
    ncols = 5
    nrows = int(np.ceil(len(seasons) / ncols))
    fig = plt.figure(figsize=(3.4 * ncols, 3.3 * nrows))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.45, wspace=0.28, top=0.95, bottom=0.03)
    price_max = p.loc[p["price_ok"], PRICE_COL].quantile(0.995)
    supply_max = p["total_supply_kg"].max() / 1000

    for i, season in enumerate(seasons):
        d = p.loc[p["season"] == season]
        inner = outer[i // ncols, i % ncols].subgridspec(2, 1, hspace=0.08, height_ratios=[1, 1])
        ax_v = fig.add_subplot(inner[0])
        ax_p = fig.add_subplot(inner[1], sharex=ax_v)

        ax_v.bar(d["date"], d["total_supply_kg"] / 1000, width=0.85, color=BLUE, linewidth=0)
        ax_v.set_ylim(0, supply_max * 1.05)
        ax_v.set_title(str(season), fontsize=10, loc="left", pad=2)
        ax_v.tick_params(labelbottom=False, labelsize=7)

        ok = d.loc[d["price_ok"]]
        ax_p.plot(ok["date"], ok[PRICE_COL], color=INK, linewidth=1.0, marker="o", markersize=1.8)
        ax_p.set_ylim(0, price_max * 1.05)
        ax_p.tick_params(labelsize=7)
        ax_p.xaxis.set_major_formatter(mpl.dates.DateFormatter("%-m月"))
        ax_p.xaxis.set_major_locator(mpl.dates.MonthLocator())

        ft = d.loc[d["is_first_tuna"]]
        for x in ft["date"]:
            ax_v.axvline(x, color=ORANGE, linewidth=1.0)
            ax_p.axvline(x, color=ORANGE, linewidth=1.0)
        ban = ((rules.get("seasons") or {}).get(season) or {}).get("ban_date")
        if ban:
            for ax in (ax_v, ax_p):
                ax.axvline(pd.Timestamp(ban), color=CRITICAL, linewidth=1.0, linestyle="--")
        if i % ncols == 0:
            ax_v.set_ylabel("日量（噸）", fontsize=8)
            ax_p.set_ylabel("東港均價\n（元/公斤）", fontsize=8)

    handles = [
        mpl.patches.Patch(color=BLUE, label="三市場合計日交易量"),
        mpl.lines.Line2D([], [], color=INK, marker="o", markersize=3, label="東港平均價（不含第一鮪日）"),
        mpl.lines.Line2D([], [], color=ORANGE, label="第一鮪日"),
        mpl.lines.Line2D([], [], color=CRITICAL, linestyle="--", label="公告停捕日"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("各漁季每日上岸量與價格", y=1.0, fontsize=13, color=INK)
    return fig


# ---------------------------------------------------------------------------
# 圖 2、3：log 價格對 log 供給
# ---------------------------------------------------------------------------
def plot_price_supply_scatter(p: pd.DataFrame) -> plt.Figure:
    """所有年份放在同一張圖：點與各年迴歸線依年份由淺到深上色。"""
    ok = p.loc[p["price_ok"]]
    seasons = sorted(ok["season"].unique())
    norm = Normalize(min(seasons), max(seasons))
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for season in seasons:
        d = ok.loc[ok["season"] == season]
        c = YEAR_CMAP(norm(season))
        ax.scatter(d["log_supply"], d["log_price"], s=10, color=c, alpha=0.55, linewidths=0)
        if len(d) >= 10:
            b, a = np.polyfit(d["log_supply"], d["log_price"], 1)
            xs = np.linspace(d["log_supply"].quantile(0.02), d["log_supply"].quantile(0.98), 20)
            ax.plot(xs, a + b * xs, color=c, linewidth=1.6)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=YEAR_CMAP)
    cb = fig.colorbar(sm, ax=ax, pad=0.02)
    cb.set_label("漁季", color=INK_2)
    cb.outline.set_visible(False)
    _log_ticks(ax)
    ax.set_xlabel("三市場合計日交易量（公斤，log 刻度）")
    ax.set_ylabel("東港平均價（元/公斤，log 刻度）")
    ax.set_title("價格與供給：各年各一條迴歸線", loc="left")
    return fig


def plot_price_supply_by_year(p: pd.DataFrame, table: pd.DataFrame) -> plt.Figure:
    """小倍數圖：每年一格，灰點為所有年份，藍點為該年，標出斜率（簡單彈性）。"""
    ok = p.loc[p["price_ok"]]
    seasons = sorted(ok["season"].unique())
    ncols = 5
    nrows = int(np.ceil(len(seasons) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows), sharex=True, sharey=True)
    for ax, season in zip(axes.flat, seasons):
        d = ok.loc[ok["season"] == season]
        ax.scatter(ok["log_supply"], ok["log_price"], s=3, color="#d0d0d0", linewidths=0)
        ax.scatter(d["log_supply"], d["log_price"], s=9, color=BLUE, linewidths=0)
        b = table.loc[season, "elasticity_ols"]
        if np.isfinite(b):
            a = d["log_price"].mean() - b * d["log_supply"].mean()
            xs = np.linspace(d["log_supply"].min(), d["log_supply"].max(), 10)
            ax.plot(xs, a + b * xs, color=INK, linewidth=1.2)
        ax.set_title(f"{season}　斜率 {b:.2f}", fontsize=9, loc="left", pad=2)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(seasons) :]:
        ax.set_visible(False)
    fig.supxlabel("log（三市場合計日交易量，公斤）", color=INK_2)
    fig.supylabel("log（東港平均價）", color=INK_2)
    fig.suptitle("各年價格對供給的斜率（未控制其他因素）", fontsize=13, color=INK)
    fig.tight_layout(rect=(0.025, 0.02, 1, 1))
    return fig


def _log_ticks(ax: plt.Axes) -> None:
    """把 log 軸刻度標成原始數值。"""
    for axis, getter in ((ax.xaxis, ax.get_xlim), (ax.yaxis, ax.get_ylim)):
        lo, hi = getter()
        cands = np.array([v * 10**k for k in range(0, 7) for v in (1, 2, 5)], dtype=float)
        cands = cands[(np.log(cands) >= lo) & (np.log(cands) <= hi)]
        axis.set_ticks(np.log(cands))
        axis.set_ticklabels([f"{v / 10000:g}萬" if v >= 10000 else f"{v:,.0f}" for v in cands])


# ---------------------------------------------------------------------------
# 圖 4：年度趨勢（三格，各自刻度）
# ---------------------------------------------------------------------------
def plot_season_trends(table: pd.DataFrame) -> plt.Figure:
    """年度總量、量加權平均價、平均魚重，上下三格共用年份軸。"""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    x = table.index
    axes[0].bar(x, table["total_t"], color=BLUE, width=0.75, label="三市場合計")
    axes[0].bar(x, table["donggang_t"], color="#0f4a96", width=0.75, label="其中東港")
    axes[0].set_ylabel("年度交易量（噸）")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].plot(x, table["avg_price_dg"], color=INK, marker="o", markersize=4)
    axes[1].set_ylabel("東港量加權均價\n（元/公斤）")
    axes[2].plot(x, table["avg_fish_kg"], color=ORANGE, marker="o", markersize=4)
    axes[2].set_ylabel("平均魚重（公斤）")
    axes[2].set_xticks(list(x)[::2])
    axes[0].set_title("年度交易量、價格與平均魚重", loc="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 圖 5：價格與上岸量對月相、星期、季內天數
# ---------------------------------------------------------------------------
def _season_demeaned(p: pd.DataFrame, col: str) -> pd.Series:
    """減去各季平均（排除年份間水準差異）。"""
    return p[col] - p.groupby("season")[col].transform("mean")


def _binned_mean(x: pd.Series, y: pd.Series, bins: np.ndarray) -> pd.DataFrame:
    """依 bins 分組，回傳每組中點、平均、95% 信賴區間半寬、樣本數。"""
    cat = pd.cut(x, bins, include_lowest=True)
    g = y.groupby(cat, observed=False)
    out = pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count()), "n": g.count()})
    out["mid"] = [iv.mid for iv in out.index]
    out["ci"] = 1.96 * out["se"]
    return out.reset_index(drop=True)


def plot_calendar_effects(p: pd.DataFrame) -> plt.Figure:
    """2 × 3 圖：上排為 log 價格（已減季平均），下排為 log 日量（已減季平均）。

    欄位依序為月相（朔望週期位置）、星期幾、季內天數。
    日量只用有交易的日子；價格排除第一鮪日。
    """
    ok = p.loc[p["price_ok"]].copy()
    tr = p.loc[p["total_supply_kg"] > 0].copy()
    ok["y"] = _season_demeaned(ok, "log_price")
    tr["y"] = _season_demeaned(tr, "log_supply")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
    for row, (d, label, color) in enumerate(
        [(ok, "log 東港均價\n（減季平均）", INK), (tr, "log 日交易量\n（減季平均）", BLUE)]
    ):
        # 月相
        b = _binned_mean(d["moon_phase"], d["y"], np.linspace(0, 1, 11))
        ax = axes[row, 0]
        ax.errorbar(b["mid"], b["mean"], yerr=b["ci"], color=color, marker="o", markersize=4, capsize=2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["新月", "上弦", "滿月", "下弦", "新月"])
        ax.set_ylabel(label)
        # 星期
        g = d.groupby("dow")["y"]
        m, ci = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
        ax = axes[row, 1]
        ax.errorbar(m.index, m.values, yerr=ci.values, color=color, marker="o", markersize=4, capsize=2,
                    linestyle="none")  # fmt: skip
        ax.set_xticks(range(7), [f"週{c}" for c in DOW_LABELS])
        # 季內天數
        b = _binned_mean(d["season_day"], d["y"], np.arange(0, 181, 10))
        b = b.loc[b["n"] >= 15]
        ax = axes[row, 2]
        ax.errorbar(b["mid"], b["mean"], yerr=b["ci"], color=color, marker="o", markersize=4, capsize=2)
        for a in axes[row]:
            a.axhline(0, color=INK_2, linewidth=0.8)
    axes[0, 0].set_title("月相", loc="left")
    axes[0, 1].set_title("星期幾", loc="left")
    axes[0, 2].set_title("季內天數（距該季第一個交易日）", loc="left")
    axes[1, 2].set_xlabel("天")
    fig.suptitle("價格與上岸量的週期性（誤差線為 95% 信賴區間）", fontsize=13, color=INK)
    fig.tight_layout()
    return fig


def calendar_effect_table(p: pd.DataFrame) -> pd.DataFrame:
    """月相、星期、季內天數與 log 價格、log 日量（皆減季平均）的簡單相關係數表。

    月相用 ``cos(2π·phase)``（滿月為 -1、新月為 1）和月面亮度兩種寫法。
    """
    ok = p.loc[p["price_ok"]].copy()
    tr = p.loc[p["total_supply_kg"] > 0].copy()
    ok["y"] = _season_demeaned(ok, "log_price")
    tr["y"] = _season_demeaned(tr, "log_supply")
    out = {}
    for name, d in (("log_price", ok), ("log_supply", tr)):
        out[name] = {
            "moon_illum": d["y"].corr(d["moon_illum"]),
            "moon_cos": d["y"].corr(np.cos(2 * np.pi * d["moon_phase"])),
            "is_weekend": d["y"].corr(d["is_weekend"].astype(float)),
            "season_day": d["y"].corr(d["season_day"]),
            "is_rain": d["y"].corr(d["is_rain"].astype(float)),
            "n": len(d),
        }
    return pd.DataFrame(out).T


def no_trade_by_dow(p: pd.DataFrame) -> pd.Series:
    """各星期幾沒有交易（休市或沒上岸）的比例，用來確認休市日。"""
    return p.groupby("dow")["no_trade"].mean().rename(index=dict(enumerate(DOW_LABELS)))
