"""M1：價格模型（反需求函數）。

- :func:`fit_ols`：log 東港均價對 log 全市場供給，年份固定效果、HAC（Newey-West）標準誤。
- :func:`fit_iv`：2SLS，用月相與天氣當作供給的工具變數，回報第一階段 F 值。
- :func:`backtest`：逐季往後的預測回測（訓練季 < 測試季），和基準比較。

變數都來自 :func:`model_frame`；分析期間從 2002 年起，排除第一鮪日與沒有成交價的日子。
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS

from bluefin.eda import load_panel

SEED = 42
HAC_LAGS = 5
ERAS: list[tuple[str, int, int]] = [("2002–2009", 2002, 2009), ("2010–2019", 2010, 2019), ("2020–2026", 2020, 2026)]
FISH_COVERAGE_MIN = 0.8

CONTROLS = "log1p_supply_l1 + log1p_supply_l2 + season_day + season_day2 + C(dow) + is_rain"
BASE_FORMULA = f"log_price ~ log_supply + {CONTROLS} + C(season)"


# ---------------------------------------------------------------------------
# 資料
# ---------------------------------------------------------------------------
def model_frame(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """建出模型用的每日資料（含沒有成交價的日子，方便算滯後項）。

    新增欄位：
    - ``log1p_supply_l1``、``log1p_supply_l2``：前 1、2 天全市場供給的 log(1+公斤)。
    - ``season_day2``：季內天數平方（除以 100 避免數值太大）。
    - ``moon_cos``、``moon_sin``：月相的週期編碼，滿月時 ``moon_cos = -1``。
    - ``rough``：颱風或風浪（天氣欄或備註）。
    - ``log_fish``：log 平均魚重，只在尾數涵蓋率 ≥ 80% 的日子有值。
    - ``era``：三個時期。
    - ``lag_log_price``：前一個有成交價日子的 log 價格（同一季內）。
    """
    p = (panel if panel is not None else load_panel()).sort_values("date").copy()
    g = p.groupby("season")["total_supply_kg"]
    p["log1p_supply_l1"] = np.log1p(g.shift(1).fillna(0))
    p["log1p_supply_l2"] = np.log1p(g.shift(2).fillna(0))
    p["season_day2"] = p["season_day"] ** 2 / 100
    p["moon_cos"] = np.cos(2 * np.pi * p["moon_phase"])
    p["moon_sin"] = np.sin(2 * np.pi * p["moon_phase"])
    p["is_rain"] = p["is_rain"].fillna(False).astype(float)
    typhoon = p["weather"].fillna("").str.contains("颱") | p["remark_typhoon"]
    p["rough"] = (typhoon | p["remark_rough_sea"]).astype(float)
    p["log_fish"] = np.log(p["avg_fish_kg_all"].where(p["fish_count_coverage"] >= FISH_COVERAGE_MIN))
    p["era"] = pd.cut(p["season"], [e[1] - 1 for e in ERAS] + [ERAS[-1][2]], labels=[e[0] for e in ERAS])
    p["lag_log_price"] = p.groupby("season")["log_price"].transform(lambda s: s.shift(1).ffill())
    p = _add_trade_day_lags(p)
    return p


def _add_trade_day_lags(p: pd.DataFrame) -> pd.DataFrame:
    """以「前一個有交易的日子」為準的滯後項（設定 B）。

    - ``log_supply_prev1``、``log_supply_prev2``：前 1、2 個有交易日子的 log 全市場供給（一定 > 0，不必加 1）。
    - ``days_since_trade``：距上一個有交易的日子幾天（同一季內；季初第一個交易日為缺值）。
    """
    p = p.copy()
    for col in ("log_supply_prev1", "log_supply_prev2", "days_since_trade"):
        p[col] = np.nan
    traded = p.loc[p["total_supply_kg"] > 0, ["season", "date", "total_supply_kg"]]
    g = traded.groupby("season")
    prev1 = g["total_supply_kg"].shift(1)
    prev2 = g["total_supply_kg"].shift(2)
    prev_date = g["date"].shift(1)
    p.loc[traded.index, "log_supply_prev1"] = np.log(prev1)
    p.loc[traded.index, "log_supply_prev2"] = np.log(prev2)
    p.loc[traded.index, "days_since_trade"] = (traded["date"] - prev_date).dt.days
    return p


def price_sample(frame: pd.DataFrame) -> pd.DataFrame:
    """價格模型樣本：有成交價、不是第一鮪日。"""
    return frame.loc[frame["price_ok"]].copy()


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------
@dataclass
class Elasticity:
    """一個 β 估計值與 95% 信賴區間。"""

    name: str
    beta: float
    se: float
    lo: float
    hi: float
    n: int
    extra: str = ""

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def fit_ols(data: pd.DataFrame, formula: str = BASE_FORMULA):
    """OLS + HAC 標準誤（資料依日期排序，maxlags = 5）。"""
    d = data.sort_values("date")
    return smf.ols(formula, data=d).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


def _elasticity(res, name: str, term: str = "log_supply", extra: str = "") -> Elasticity:
    lo, hi = res.conf_int().loc[term]
    return Elasticity(name, res.params[term], res.bse[term], lo, hi, int(res.nobs), extra)


def ols_specs(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """跑幾個 OLS 設定，回傳 β 表與各模型結果。

    1. 基準：年份固定效果 + 前兩天供給 + 季內天數（二次）+ 星期 + 下雨。
    2. 加 log 平均魚重（品質代理變數；樣本限魚重涵蓋率 ≥ 80% 的日子）。
    3. 分時期的 β（log 供給 × 時期）。
    4. 加配額使用比例（只在 season_rules.yaml 有配額的年份）。
    """
    s = price_sample(frame)
    out: dict[str, object] = {}
    rows: list[Elasticity] = []

    out["base"] = fit_ols(s)
    rows.append(_elasticity(out["base"], "基準 OLS", extra=f"R²={out['base'].rsquared:.2f}"))

    sf = s.loc[s["log_fish"].notna()]
    out["fish"] = fit_ols(sf, BASE_FORMULA + " + log_fish")
    rows.append(
        _elasticity(out["fish"], "加平均魚重", extra=f"魚重係數 {out['fish'].params['log_fish']:.2f}")
    )

    out["era"] = fit_ols(s, f"log_price ~ log_supply:C(era) + {CONTROLS} + C(season)")
    for label, *_ in ERAS:
        rows.append(_elasticity(out["era"], f"時期 {label}", term=f"log_supply:C(era)[{label}]"))

    sq = s.loc[s["quota_used_ratio"].notna()]
    out["quota"] = fit_ols(sq, BASE_FORMULA + " + quota_used_ratio")
    rows.append(
        _elasticity(
            out["quota"],
            "加配額使用比例",
            extra=f"年份 {sorted(sq['season'].unique())}；配額係數 {out['quota'].params['quota_used_ratio']:.2f}",
        )
    )
    return pd.DataFrame([r.as_dict() for r in rows]).set_index("name"), out


# ---------------------------------------------------------------------------
# 2SLS
# ---------------------------------------------------------------------------
IV_SETS: dict[str, list[str]] = {
    "月相": ["moon_cos", "moon_sin"],
    "月相＋天氣": ["moon_cos", "moon_sin", "is_rain", "rough"],
}


def fit_iv(frame: pd.DataFrame, instruments: list[str], seasons: tuple[int, int] | None = None):
    """2SLS：log 供給為內生變數。

    天氣（下雨、風浪）當作工具變數時，就不放在外生控制變數裡。
    標準誤用 kernel（Bartlett，等同 Newey-West）。
    """
    s = price_sample(frame).sort_values("date")
    if seasons:
        s = s.loc[s["season"].between(*seasons)]
    exog_controls = ["log1p_supply_l1", "log1p_supply_l2", "season_day", "season_day2"]
    if "is_rain" not in instruments:
        exog_controls.append("is_rain")
    dummies = pd.get_dummies(s[["season", "dow"]].astype(str), drop_first=True, dtype=float)
    exog = pd.concat([pd.Series(1.0, index=s.index, name="const"), s[exog_controls], dummies], axis=1)
    res = IV2SLS(s["log_price"], exog, s[["log_supply"]], s[instruments]).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=HAC_LAGS
    )
    return res


def iv_table(frame: pd.DataFrame) -> pd.DataFrame:
    """不同工具變數組合、不同時期的 2SLS β 與第一階段 F 值。"""
    rows: list[dict[str, object]] = []
    for label, inst in IV_SETS.items():
        for period, rng in [("全期間", None), ("2020–2026", (2020, 2026))]:
            res = fit_iv(frame, inst, rng)
            diag = res.first_stage.diagnostics.loc["log_supply"]
            lo, hi = res.conf_int().loc["log_supply"]
            overid = np.nan
            if len(inst) > 1:
                try:
                    overid = float(res.wooldridge_overid.pval)
                except Exception:  # noqa: BLE001 - 檢定在某些設定下無法計算
                    overid = np.nan
            rows.append(
                {
                    "工具變數": label,
                    "期間": period,
                    "beta": res.params["log_supply"],
                    "lo": lo,
                    "hi": hi,
                    "first_stage_F": float(diag["f.stat"]),
                    "partial_R2": float(diag["partial.rsquared"]),
                    "overid_p": overid,
                    "n": int(res.nobs),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 逐季回測（預測）
# ---------------------------------------------------------------------------
PRED_FEATURES: list[str] = [
    "lag_log_price",
    "log_supply",
    "log1p_supply_l1",
    "log1p_supply_l2",
    "season_day",
    "season_day2",
    "is_rain",
    "dow",
]
PRED_FORMULA = (
    "log_price ~ lag_log_price + log_supply + log1p_supply_l1 + log1p_supply_l2"
    " + season_day + season_day2 + is_rain + C(dow)"
)


def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    return {
        "rmse_log": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "mape": float(np.mean(np.abs(np.exp(yhat) / np.exp(y) - 1))),
    }


def fit_predictor(train: pd.DataFrame):
    """預測用的混合 OLS（不含年份固定效果，因為測試季的固定效果未知）。"""
    return smf.ols(PRED_FORMULA, data=train).fit()


def backtest(frame: pd.DataFrame, test_seasons: range = range(2012, 2027)) -> pd.DataFrame:
    """逐季往後回測：用測試季之前的所有季訓練，預測測試季每個交易日的 log 價格。

    條件：當天的全市場供給已知（實務上來自 M2 預測或當天開盤前的到港資訊）。
    模型：
    - ``naive``：前一個交易日的價格（持續性基準）。
    - ``ma5``：前 5 個交易日 log 價格的平均。
    - ``ols``：:data:`PRED_FORMULA`。
    - ``lgbm``：LightGBM，特徵同上。
    """
    s = price_sample(frame).dropna(subset=["lag_log_price"]).sort_values("date")
    s["ma5"] = s.groupby("season")["log_price"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    rows: list[dict[str, object]] = []
    for test in test_seasons:
        tr, te = s.loc[s["season"] < test], s.loc[s["season"] == test]
        if te.empty:
            continue
        y = te["log_price"].to_numpy()
        preds = {
            "naive": te["lag_log_price"].to_numpy(),
            "ma5": te["ma5"].fillna(te["lag_log_price"]).to_numpy(),
            "ols": fit_predictor(tr).predict(te).to_numpy(),
        }
        gbm = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=SEED, verbose=-1,
        )  # fmt: skip
        gbm.fit(tr[PRED_FEATURES], tr["log_price"])
        preds["lgbm"] = gbm.predict(te[PRED_FEATURES])
        for model, yhat in preds.items():
            rows.append({"season": test, "model": model, "n": len(te), **_metrics(y, yhat)})
    return pd.DataFrame(rows)


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """各模型在所有測試季的平均誤差，以及勝過持續性基準的季數。"""
    wide = bt.pivot(index="season", columns="model", values="rmse_log")
    summary = bt.groupby("model")[["rmse_log", "mape"]].mean()
    summary["beats_naive_seasons"] = [(wide[m] < wide["naive"]).sum() for m in summary.index]
    summary["n_seasons"] = len(wide)
    return summary.sort_values("rmse_log")


# ---------------------------------------------------------------------------
# 給最佳化用的需求函數
# ---------------------------------------------------------------------------
def recent_elasticity(frame: pd.DataFrame) -> Elasticity:
    """2020–2026 年的 OLS β（基準設定），給第 5 階段最佳化與反事實模擬使用。"""
    s = price_sample(frame)
    res = fit_ols(s.loc[s["season"] >= 2020])
    return _elasticity(res, "OLS 2020–2026")


# ---------------------------------------------------------------------------
# 滯後項設定比較：日曆日（A） vs 前一個交易日 + 距上次交易天數（B）
# ---------------------------------------------------------------------------
LAG_SPECS: dict[str, str] = {
    "A：日曆日滯後": "log1p_supply_l1 + log1p_supply_l2",
    "B：交易日滯後＋距上次交易天數": "log_supply_prev1 + log_supply_prev2 + days_since_trade",
}
_COMMON_TERMS = "season_day + season_day2 + is_rain + C(dow)"


def lag_comparison_sample(frame: pd.DataFrame) -> pd.DataFrame:
    """兩種設定共用的樣本：有成交價、前一個交易價格與前兩個交易日的量都存在。"""
    s = price_sample(frame)
    return s.dropna(subset=["lag_log_price", "log_supply_prev1", "log_supply_prev2", "days_since_trade"])


def compare_lag_specs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在相同樣本上比較兩種滯後設定。

    Returns:
        (β 與配適度表, 滯後項係數表)。β 表含全期間與 2020–2026 年；
        ``cum_3day`` 是當天加前兩期供給係數的和（設定 A 的滯後項是 log(1+量)，相加只是近似）；
        配適度用 adjusted R² 與 AIC（同樣本才可比較）。
    """
    s = lag_comparison_sample(frame)
    beta_rows: list[dict[str, object]] = []
    coef_rows: list[dict[str, object]] = []
    for name, lags in LAG_SPECS.items():
        formula = f"log_price ~ log_supply + {lags} + {_COMMON_TERMS} + C(season)"
        for period, d in (("全期間", s), ("2020–2026", s.loc[s["season"] >= 2020])):
            res = fit_ols(d, formula)
            e = _elasticity(res, name)
            # 三天累計效果：當天與前兩期供給係數相加（設定 B 的滯後項是 log 量，才能直接相加成彈性）
            supply_terms = ["log_supply", *[t for t in lags.split(" + ") if "supply" in t]]
            tt = res.t_test(" + ".join(supply_terms) + " = 0")
            cum_lo, cum_hi = np.asarray(tt.conf_int()).ravel()
            beta_rows.append(
                {"設定": name, "期間": period, "beta": e.beta, "lo": e.lo, "hi": e.hi,
                 "cum_3day": float(np.asarray(tt.effect).ravel()[0]), "cum_lo": cum_lo, "cum_hi": cum_hi,
                 "adj_R2": res.rsquared_adj, "AIC": res.aic, "n": e.n}
            )  # fmt: skip
            if period == "全期間":
                ci = res.conf_int()
                for term in lags.split(" + "):
                    coef_rows.append(
                        {"設定": name, "變數": term, "coef": res.params[term], "lo": ci.loc[term, 0],
                         "hi": ci.loc[term, 1], "p": res.pvalues[term]}
                    )  # fmt: skip
    return pd.DataFrame(beta_rows), pd.DataFrame(coef_rows)


def backtest_lag_specs(frame: pd.DataFrame, test_seasons: range = range(2012, 2027)) -> pd.DataFrame:
    """兩種滯後設定的預測模型（OLS 與 LightGBM）逐季回測，樣本相同。"""
    s = lag_comparison_sample(frame).sort_values("date")
    rows: list[dict[str, object]] = []
    for name, lags in LAG_SPECS.items():
        formula = f"log_price ~ lag_log_price + log_supply + {lags} + {_COMMON_TERMS}"
        feats = ["lag_log_price", "log_supply", *lags.split(" + "), "season_day", "season_day2", "is_rain", "dow"]
        for test in test_seasons:
            tr, te = s.loc[s["season"] < test], s.loc[s["season"] == test]
            if te.empty:
                continue
            y = te["log_price"].to_numpy()
            gbm = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=SEED, verbose=-1,
            )  # fmt: skip
            gbm.fit(tr[feats], tr["log_price"])
            preds = {
                "ols": smf.ols(formula, data=tr).fit().predict(te).to_numpy(),
                "lgbm": gbm.predict(te[feats]),
            }
            for model, yhat in preds.items():
                rows.append({"spec": name, "model": model, "season": test, "n": len(te), **_metrics(y, yhat)})
    return pd.DataFrame(rows)
