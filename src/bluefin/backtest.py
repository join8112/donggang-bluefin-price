"""第 5 階段：價格展望、情境 A 的歷史回測、2024 與 2025 年反事實模擬。

反事實模擬的假設（README 有說明）：
- 需求函數 ``P_t = A_t · S_t^β``，β 取 M1 的 2020–2026 年 OLS 估計；
  ``A_t = P_t / S_t^β`` 由實際價格反推，所以實際的上岸安排會完全重現實際收益。
- 收益 = 東港平均價 × 三市場合計量（假設各市場價格同步變動）。
- 只重新分配「東港有成交價、且不是第一鮪日」的交易日，總量不變；延後天數以交易日計。
- 結果是模型估計的反事實，不是實際可達成的保證。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bluefin import price_model as pm
from bluefin import supply_model as sm
from bluefin.optimize import VesselParams, optimize_allocation, plan_single_vessel, revenue

SCENARIO_WEIGHTS = {0: 0.25, 1: 0.5, 2: 0.25}  # 上岸量 10%、50%、90% 分位數情境的權重
Z90 = 1.2816


# ---------------------------------------------------------------------------
# 價格展望（M2 上岸量分位數 → M1 價格）
# ---------------------------------------------------------------------------
class Forecaster:
    """用某季以前的資料訓練 M1 預測模型與 M2 LightGBM 分位數模型，產生價格展望。"""

    def __init__(self, frame: pd.DataFrame, ff: pd.DataFrame, train_before: int) -> None:
        s = pm.price_sample(frame).dropna(subset=["lag_log_price"])
        self.price = pm.fit_predictor(s.loc[s["season"] < train_before])
        self.sigma = float(np.sqrt(self.price.scale))
        self.supply = sm.LGBMQuantileModel().fit(ff.loc[ff["season"] < train_before])
        self.frame = frame.set_index("date")
        self.ff = ff

    def outlook(self, origin: pd.Timestamp) -> pd.DataFrame:
        """第 origin 天收盤後，對 h = 1、2、3 天後拍賣的價格展望。

        價格的期望值以上岸量三個分位數情境加權（0.25、0.5、0.25），並加上 M1 殘差的對數常態修正。
        ``price_p10`` 取高供給情境再減 1.28σ，``price_p90`` 取低供給情境再加 1.28σ（近似值）。
        h ≥ 2 時，前一天的供給用中位數預測，前一個價格沿用 origin 當天的價格。
        """
        rows = self.ff.loc[self.ff["origin"] == origin].sort_values("h")
        if rows.empty:
            return pd.DataFrame()
        q = self.supply.predict(rows)["q"]
        today = self.frame.loc[origin]
        lag_price = today["log_price"] if np.isfinite(today["log_price"]) else today["lag_log_price"]
        prev_s = [today["total_supply_kg"], self.frame["total_supply_kg"].get(origin - pd.Timedelta(days=1), 0.0)]
        out: list[dict[str, float]] = []
        for i, (_, r) in enumerate(rows.iterrows()):
            tgt = self.frame.loc[r["target_date"]]
            preds: dict[int, float] = {}
            for j in SCENARIO_WEIGHTS:
                s_q = q[i, j]
                if s_q <= 0:
                    continue
                x = pd.DataFrame(
                    {
                        "lag_log_price": [lag_price],
                        "log_supply": [np.log(s_q)],
                        "log1p_supply_l1": [np.log1p(prev_s[0])],
                        "log1p_supply_l2": [np.log1p(prev_s[1])],
                        "season_day": [tgt["season_day"]],
                        "season_day2": [tgt["season_day"] ** 2 / 100],
                        "is_rain": [0.0],
                        "dow": [tgt["dow"]],
                    }
                )
                preds[j] = float(self.price.predict(x).iloc[0])
            prev_s = [q[i, 1], prev_s[0]]
            if not preds:
                continue
            w = np.array([SCENARIO_WEIGHTS[j] for j in preds])
            mean = float(np.sum(w * np.exp(np.array(list(preds.values())) + self.sigma**2 / 2)) / w.sum())
            out.append(
                {
                    "h": int(r["h"]),
                    "target_date": r["target_date"],
                    "supply_p10": q[i, 0],
                    "supply_p50": q[i, 1],
                    "supply_p90": q[i, 2],
                    "price_mean": mean,
                    "price_p10": float(np.exp(preds[max(preds)] - Z90 * self.sigma)),
                    "price_p90": float(np.exp(preds[min(preds)] + Z90 * self.sigma)),
                }
            )
        return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 情境 A 歷史回測
# ---------------------------------------------------------------------------
def _realized_sale(frame: pd.DataFrame, origin: pd.Timestamp, h: int) -> tuple[float, int] | None:
    """第 origin+h 天起第一個有成交價的日子：（價格, 等待天數）。"""
    s = frame.loc[(frame.index >= origin + pd.Timedelta(days=h)) & frame["price_ok"], "avg_price_donggang"]
    if s.empty:
        return None
    return float(s.iloc[0]), (s.index[0] - origin).days - 1


def evaluate_vessel_policy(
    frame: pd.DataFrame, ff: pd.DataFrame, season: int, params: VesselParams | None = None
) -> pd.DataFrame:
    """情境 A 在某一季的歷史回測：每個有成交價的日子都當作一次決策點。

    比較「依模型建議等待」與「一律明天進港」的實際收益（用實際成交價計算）。
    """
    params = params or VesselParams()
    fc = Forecaster(frame, ff, train_before=season)
    fr = frame.set_index("date")
    days = fr.loc[(fr["season"] == season) & fr["price_ok"]].index
    rows: list[dict[str, object]] = []
    for origin in days:
        ol = fc.outlook(origin)
        if ol.empty:
            continue
        plan = plan_single_vessel(ol, params)
        h_rec = int(plan.loc[plan["recommended"], "h"].iloc[0])
        realized = {}
        for label, h in (("model", h_rec), ("always_next_day", 1)):
            sale = _realized_sale(fr, origin, h)
            if sale is None:
                break
            price, wait = sale
            kg = params.catch_kg(wait)
            realized[label] = kg * price * (1 - params.daily_decay) ** wait - params.daily_cost * wait
        if len(realized) == 2:
            rows.append({"origin": origin, "h_recommended": h_rec, **realized})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 反事實模擬
# ---------------------------------------------------------------------------
def counterfactual(
    frame: pd.DataFrame,
    season: int,
    beta: float,
    max_delays: tuple[int | None, ...] = (1, 2, 3, None),
) -> pd.DataFrame:
    """把某季的全市場上岸量重新分配到各交易日，總量不變，比較總收益。

    情境：
    - ``實際``：原本的安排（必定等於實際收益）。
    - ``平均攤平``：總量平均分到每個交易日。
    - ``最佳（最多延後 k 天）``：魚不能早於實際上岸日上岸，最多延後 k 個交易日。
    - ``最佳（不限延後）``：只限總量與每日上限（理論上限，不考慮魚何時捕到）。
    每日上限一律取該季實際最大日量。
    """
    d = pm.price_sample(frame)
    d = d.loc[d["season"] == season].sort_values("date")
    S = d["total_supply_kg"].to_numpy() / 1000  # 公噸，數值較穩定
    P = d["avg_price_donggang"].to_numpy()
    A = P / np.power(S, beta)
    Q, cap, zero = S.sum(), S.max(), np.zeros_like(S)
    actual = float((P * S).sum())

    plans: dict[str, np.ndarray] = {"實際": S, "平均攤平": np.full_like(S, Q / len(S))}
    x_prev = S  # 延後上限放寬時，上一個解仍然可行，拿來當起始值（確保結果不會變差）
    for k in max_delays:
        label = f"最佳（最多延後 {k} 天）" if k is not None else "最佳（不限延後）"
        res = optimize_allocation(
            A, zero, Q, beta, cap=cap, available=S if k is not None else None, max_delay=k, x0=x_prev
        )
        if revenue(res.x, A, zero, beta) < revenue(x_prev, A, zero, beta):
            res.x = x_prev  # SLSQP 偶爾停在較差的點；保留已知可行的較佳解
        plans[label] = x_prev = res.x
    rows = []
    for label, x in plans.items():
        rev = revenue(x, A, zero, beta)
        rows.append(
            {
                "season": season,
                "beta": beta,
                "scenario": label,
                "revenue_million": rev / 1000,  # 公噸 × 元/公斤 = 千元 → 百萬元
                "change_pct": (rev / actual - 1) * 100,
                "max_day_t": float(x.max()),
                "days": len(S),
            }
        )
    return pd.DataFrame(rows)


def counterfactual_with_sensitivity(frame: pd.DataFrame, seasons: tuple[int, ...] = (2024, 2025)) -> pd.DataFrame:
    """β 取點估計與 95% 信賴區間上下限，各跑一次反事實模擬。"""
    e = pm.recent_elasticity(frame)
    out = []
    for season in seasons:
        for label, b in (("β 下限", e.lo), ("β 點估計", e.beta), ("β 上限", e.hi)):
            cf = counterfactual(frame, season, float(b))
            cf.insert(2, "beta_case", label)
            out.append(cf)
    return pd.concat(out, ignore_index=True)


def allocation_path(frame: pd.DataFrame, season: int, beta: float, max_delay: int | None = 2) -> pd.DataFrame:
    """實際與最佳安排的逐日量價，給作圖用。"""
    d = pm.price_sample(frame)
    d = d.loc[d["season"] == season].sort_values("date")
    S = d["total_supply_kg"].to_numpy() / 1000
    P = d["avg_price_donggang"].to_numpy()
    A = P / np.power(S, beta)
    res = optimize_allocation(
        A, np.zeros_like(S), S.sum(), beta, cap=S.max(), available=S if max_delay is not None else None,
        max_delay=max_delay,
    )  # fmt: skip
    return pd.DataFrame(
        {
            "date": d["date"].to_numpy(),
            "actual_t": S,
            "optimal_t": res.x,
            "actual_price": P,
            "optimal_price": A * np.power(np.maximum(res.x, 1e-9), beta),
        }
    )


# ---------------------------------------------------------------------------
# 情境 B：滾動式規劃（單一決策點的示範）
# ---------------------------------------------------------------------------
def fleet_plan(
    fc: Forecaster, origin: pd.Timestamp, Q_kg: float, cap_kg: float, beta: float, cost: float = 0.0
) -> pd.DataFrame:
    """第 origin 天收盤後，船隊（或收購商）規劃未來 3 天各上岸多少。

    同業上岸量用 M2 的 10%、50%、50%、90% 分位數當作四組等權重情境（中位數算兩次，等同權重 0.25、0.5、0.25）。
    需求規模 ``A_t`` 由 M1 在中位數情境下的期望價格反推：``A_t = E[P_t] / S50_t^β``。
    實務上每天收盤後用最新資料重算一次（滾動式規劃），只執行第一天的決定。
    """
    ol = fc.outlook(origin)
    S = np.vstack([ol["supply_p10"], ol["supply_p50"], ol["supply_p50"], ol["supply_p90"]]) / 1000
    S = np.maximum(S, 1e-3)
    A = ol["price_mean"].to_numpy() / np.power(np.maximum(ol["supply_p50"].to_numpy() / 1000, 1e-3), beta)
    A = np.broadcast_to(A, S.shape)
    res = optimize_allocation(A, S, Q_kg / 1000, beta, cap=cap_kg / 1000, cost=cost, equality=False)
    out = ol[["h", "target_date", "supply_p50", "price_mean"]].copy()
    out["plan_kg"] = res.x * 1000
    out["price_after_plan"] = A[0] * np.power(np.maximum(S[1] + res.x, 1e-9), beta)
    return out
