"""M2：全市場黑鮪上岸量預測（未來 1、2、3 天，含 10%、50%、90% 分位數）。

預測起點是第 t 天收盤後（已知 t 天以前的量），目標是 t+h 天的 ``total_supply_kg``。
目標日的月相、星期、季內天數、是否已公告停捕都視為事先已知。

模型：
- ``ma7``：前 7 天（含沒有交易的日子）平均；分位數取這 7 天的經驗分位數。
- ``last_year``：去年同一日期前後 3 天的量；分位數同上。
- ``negbin``：兩段式負二項 GLM（statsmodels）：Logit 判斷有沒有交易，負二項估計量；分位數由混合分配算出。
- ``lgbm``：LightGBM 分位數迴歸。

回測：逐季往後，訓練季 < 測試季。指標：MAE（中位數預測）、pinball loss、10–90% 區間涵蓋率。
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from bluefin.eda import load_panel

SEED = 42
HORIZONS = (1, 2, 3)
QUANTILES = (0.1, 0.5, 0.9)
NB_UNIT_KG = 100.0  # 負二項模型以 100 公斤為一個計數單位

FEATURES: list[str] = [
    "log1p_s0",
    "log1p_s1",
    "log1p_s2",
    "log1p_s3",
    "log1p_ma3",
    "log1p_ma7",
    "log1p_cum",
    "quota_ratio_f",
    "quota_known",
    "t_season_day",
    "t_season_day2",
    "t_moon_cos",
    "t_moon_sin",
    "t_after_ban",
    "t_sunday",
    "tag_rule",
    "h",
]


# ---------------------------------------------------------------------------
# 資料
# ---------------------------------------------------------------------------
def forecast_frame(panel: pd.DataFrame | None = None, horizons: tuple[int, ...] = HORIZONS) -> pd.DataFrame:
    """每個（預測起點 t, 預測天數 h）一列；目標 ``y`` = t+h 天的全市場供給（公斤）。

    只保留 t 與 t+h 都在同一季面板範圍內的組合。
    """
    p = (panel if panel is not None else load_panel()).sort_values("date").reset_index(drop=True)
    p["moon_cos"] = np.cos(2 * np.pi * p["moon_phase"])
    p["moon_sin"] = np.sin(2 * np.pi * p["moon_phase"])
    g = p.groupby("season")["total_supply_kg"]
    base = pd.DataFrame({"season": p["season"], "origin": p["date"]})
    for k in range(4):
        base[f"log1p_s{k}"] = np.log1p(g.shift(k).fillna(0))
    base["log1p_ma3"] = np.log1p(g.transform(lambda s: s.rolling(3, min_periods=1).mean()))
    base["ma7"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
    base["log1p_ma7"] = np.log1p(base["ma7"])
    base["log1p_cum"] = np.log1p(p["cum_supply_kg"])
    base["quota_known"] = p["quota_used_ratio"].notna().astype(float)
    base["quota_ratio_f"] = p["quota_used_ratio"].fillna(0.0)
    base["tag_rule"] = (p["season"] >= 2025).astype(float)  # 2025 年起標籤管理
    # 前 7 天的值，給基準分位數用
    for k in range(7):
        base[f"_s{k}"] = g.shift(k)

    frames: list[pd.DataFrame] = []
    for h in horizons:
        tgt = p.groupby("season")[
            ["date", "total_supply_kg", "season_day", "moon_cos", "moon_sin", "after_ban", "dow"]
        ].shift(-h)
        f = base.copy()
        f["h"] = float(h)
        f["target_date"] = tgt["date"]
        f["y"] = tgt["total_supply_kg"]
        f["t_season_day"] = tgt["season_day"]
        f["t_season_day2"] = tgt["season_day"] ** 2 / 100
        f["t_moon_cos"] = tgt["moon_cos"]
        f["t_moon_sin"] = tgt["moon_sin"]
        f["t_after_ban"] = tgt["after_ban"].astype(float)
        f["t_sunday"] = (tgt["dow"] == 6).astype(float)
        frames.append(f.dropna(subset=["y"]))
    out = pd.concat(frames, ignore_index=True)
    out = _add_last_year(out, p)
    return out


def _add_last_year(f: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """去年同一日期前後 3 天的量（沒有資料的日子當 0）。"""
    daily = p.set_index("date")["total_supply_kg"]
    vals: list[list[float]] = []
    for d in f["target_date"]:
        ly = d - pd.DateOffset(years=1)
        win = pd.date_range(ly - pd.Timedelta(days=3), ly + pd.Timedelta(days=3))
        vals.append(daily.reindex(win).fillna(0).tolist())
    arr = np.array(vals)
    for k in range(arr.shape[1]):
        f[f"_ly{k}"] = arr[:, k]
    return f


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def _window_quantiles(f: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [c for c in f.columns if c.startswith(prefix)]
    return np.nanquantile(f[cols].to_numpy(dtype=float), QUANTILES, axis=1).T


def predict_baselines(f: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """兩個基準：前 7 天平均、去年同期。回傳 {模型: {"point", "q"}}。"""
    return {
        "ma7": {"point": f["ma7"].to_numpy(), "q": _window_quantiles(f, "_s")},
        "last_year": {"point": f[[c for c in f if c.startswith("_ly")]].mean(axis=1).to_numpy(),
                      "q": _window_quantiles(f, "_ly")},
    }  # fmt: skip


class NegBinModel:
    """兩段式（hurdle）負二項模型，以 100 公斤為計數單位。

    約三成的日子沒有交易（休市或沒有船進港），直接用負二項會讓離散參數過大，
    所以拆成兩段：
    1. Logit：當天有沒有交易。
    2. 負二項 GLM（log 連結）：有交易時的量。α 以最大概似在格點上搜尋。
    分位數由「機率 1-p 為 0、機率 p 為負二項」的混合分配算出。
    """

    def fit(self, train: pd.DataFrame) -> NegBinModel:
        # 訓練期間沒有變化的特徵（例如 2012 年以前的配額、標籤欄位）要拿掉，否則矩陣奇異
        self.features = [c for c in FEATURES if train[c].std() > 0]
        X = sm.add_constant(train[self.features], has_constant="add")
        y = np.round(train["y"] / NB_UNIT_KG)
        pos = (y > 0).to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.logit = sm.GLM(pos.astype(float), X, family=sm.families.Binomial()).fit()
            # α 以最大概似在對數格點上搜尋（動差法對離群值太敏感）
            fits = {
                a: sm.GLM(y[pos], X[pos], family=sm.families.NegativeBinomial(alpha=a)).fit()
                for a in np.logspace(-2, 1, 13)
            }
            self.alpha = max(fits, key=lambda a: fits[a].llf)
            self.nb = fits[self.alpha]
        return self

    def predict(self, test: pd.DataFrame) -> dict[str, np.ndarray]:
        X = sm.add_constant(test[self.features], has_constant="add").to_numpy()
        p_trade = 1 / (1 + np.exp(-np.clip(X @ self.logit.params.to_numpy(), -30, 30)))
        mu = np.exp(np.clip(X @ self.nb.params.to_numpy(), -20, 20))
        n = 1.0 / self.alpha
        qs = []
        for a in QUANTILES:
            # 混合分配的分位數：a ≤ 1-p 時為 0，否則取負二項的 (a-(1-p))/p 分位數
            inner = np.clip((a - (1 - p_trade)) / np.maximum(p_trade, 1e-9), 0, 1 - 1e-9)
            q = stats.nbinom.ppf(inner, n, n / (n + mu))
            qs.append(np.where(a <= 1 - p_trade, 0.0, q))
        q = np.column_stack(qs) * NB_UNIT_KG
        return {"point": q[:, 1], "q": q, "mean": p_trade * mu * NB_UNIT_KG}


class LGBMQuantileModel:
    """LightGBM 分位數迴歸，每個分位數一個模型；目標取 log1p。"""

    def fit(self, train: pd.DataFrame) -> LGBMQuantileModel:
        self.models = {}
        for a in QUANTILES:
            m = lgb.LGBMRegressor(
                objective="quantile", alpha=a, n_estimators=400, learning_rate=0.03, num_leaves=15,
                min_child_samples=30, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1,
            )  # fmt: skip
            m.fit(train[FEATURES], np.log1p(train["y"]))
            self.models[a] = m
        return self

    def predict(self, test: pd.DataFrame) -> dict[str, np.ndarray]:
        q = np.column_stack([np.expm1(self.models[a].predict(test[FEATURES])) for a in QUANTILES])
        q = np.sort(np.clip(q, 0, None), axis=1)  # 避免分位數交錯
        return {"point": q[:, 1], "q": q}


# ---------------------------------------------------------------------------
# 指標與回測
# ---------------------------------------------------------------------------
def pinball(y: np.ndarray, q: np.ndarray) -> float:
    """三個分位數的平均 pinball loss（公斤）。"""
    losses = []
    for j, a in enumerate(QUANTILES):
        e = y - q[:, j]
        losses.append(np.mean(np.maximum(a * e, (a - 1) * e)))
    return float(np.mean(losses))


def evaluate(y: np.ndarray, pred: dict[str, np.ndarray]) -> dict[str, float]:
    """MAE（點預測）、pinball loss、10–90% 區間涵蓋率。"""
    q = pred["q"]
    return {
        "mae_kg": float(np.mean(np.abs(y - pred["point"]))),
        "pinball_kg": pinball(y, q),
        "coverage_80": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
    }


def backtest(f: pd.DataFrame, test_seasons: range = range(2012, 2027)) -> pd.DataFrame:
    """逐季往後回測，每個測試季、每個預測天數、每個模型一列。"""
    rows: list[dict[str, object]] = []
    for test in test_seasons:
        tr, te = f.loc[f["season"] < test], f.loc[f["season"] == test]
        if te.empty:
            continue
        preds = predict_baselines(te)
        preds["negbin"] = NegBinModel().fit(tr).predict(te)
        preds["lgbm"] = LGBMQuantileModel().fit(tr).predict(te)
        for h in HORIZONS:
            mask = (te["h"] == h).to_numpy()
            y = te.loc[mask, "y"].to_numpy()
            for model, pr in preds.items():
                sub = {k: v[mask] for k, v in pr.items()}
                rows.append({"season": test, "h": h, "model": model, "n": int(mask.sum()), **evaluate(y, sub)})
    return pd.DataFrame(rows)


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """各模型 × 預測天數的平均指標，以及 MAE 勝過 7 天平均基準的季數。"""
    s = bt.groupby(["h", "model"])[["mae_kg", "pinball_kg", "coverage_80"]].mean()
    wide = bt.pivot_table(index=["season", "h"], columns="model", values="mae_kg")
    beats = {m: (wide[m] < wide["ma7"]).groupby(level="h").sum() for m in wide.columns}
    s["beats_ma7_seasons"] = [beats[m].loc[h] for h, m in s.index]
    return s
