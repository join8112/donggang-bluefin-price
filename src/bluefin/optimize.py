"""第 5 階段：上岸安排的最佳化。

情境 A（單一漁船，價格接受者）：:func:`plan_single_vessel`
    比較「明天進港」與「再等 1 到 H-1 天」的期望收益。

情境 B（會影響價格的大量買家或船隊）：:func:`optimize_allocation`
    max Σ_t [ A_t · x_t · (S_t + x_t)^β − c · x_t ]
    s.t. Σ_t x_t ≤ Q，0 ≤ x_t ≤ cap_t，以及（選用）延後上岸天數上限。
    當 −1 < β < 0 時，每天的收益對 x_t 是凹函數，問題有唯一最佳解，用 SLSQP 求解。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# 情境 A
# ---------------------------------------------------------------------------
@dataclass
class VesselParams:
    """單一漁船的參數。"""

    tags: int = 12  # 本航次標籤上限（例如 CT3 在配額 70% 前為 12 張）
    avg_fish_kg: float = 180.0  # 平均魚重
    fish_on_board: int | None = None  # 目前船上尾數；None 表示裝滿標籤
    daily_cost: float = 30_000.0  # 每多待一天的成本（油料、人事），元
    daily_decay: float = 0.02  # 每多待一天的品質折損（價格打折比例）
    daily_extra_fish: float = 0.0  # 多待一天預期多捕的尾數（受標籤上限限制）

    def catch_kg(self, extra_days: int) -> float:
        n0 = self.tags if self.fish_on_board is None else self.fish_on_board
        n = min(self.tags, n0 + self.daily_extra_fish * extra_days)
        return n * self.avg_fish_kg


def plan_single_vessel(outlook: pd.DataFrame, params: VesselParams) -> pd.DataFrame:
    """依價格展望比較各進港日的期望收益。

    Args:
        outlook: 每列一個候選拍賣日，欄位 ``h``（第幾天後拍賣，1 為明天）、
            ``price_mean``（期望價格）、可選 ``price_p10``、``price_p90``。
        params: 漁船參數。

    Returns:
        各選項的期望收益（扣除等待成本），以及是否為建議選項。
        等待天數 = h − 1；先上岸的魚以明天為基準，不折損。
    """
    rows: list[dict[str, float]] = []
    for _, r in outlook.sort_values("h").iterrows():
        wait = int(r["h"]) - 1
        kg = params.catch_kg(wait)
        factor = (1 - params.daily_decay) ** wait
        row = {
            "h": int(r["h"]),
            "wait_days": wait,
            "catch_kg": kg,
            "price_mean": r["price_mean"],
            "expected_revenue": kg * r["price_mean"] * factor - params.daily_cost * wait,
        }
        for q in ("p10", "p90"):
            if f"price_{q}" in r:
                row[f"revenue_{q}"] = kg * r[f"price_{q}"] * factor - params.daily_cost * wait
        rows.append(row)
    out = pd.DataFrame(rows)
    out["recommended"] = out["expected_revenue"] == out["expected_revenue"].max()
    return out


# ---------------------------------------------------------------------------
# 情境 B
# ---------------------------------------------------------------------------
@dataclass
class AllocationResult:
    """情境 B 的解。"""

    x: np.ndarray  # 每天上岸量（與輸入同單位）
    revenue: float  # 期望收益（扣除成本）
    success: bool
    message: str


def revenue(x: np.ndarray, A: np.ndarray, S: np.ndarray, beta: float, cost: float = 0.0) -> float:
    """Σ_t mean_k [A_kt · x_t · (S_kt + x_t)^β] − c · Σ x_t。A、S 可為 (T,) 或 (K, T)（K 組情境）。"""
    A2, S2 = np.atleast_2d(A), np.atleast_2d(S)
    tot = S2 + x
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(tot > 0, A2 * x * np.power(np.where(tot > 0, tot, 1.0), beta), 0.0)
    return float(r.sum(axis=1).mean() - cost * x.sum())


def _revenue_grad(x: np.ndarray, A: np.ndarray, S: np.ndarray, beta: float, cost: float) -> np.ndarray:
    A2, S2 = np.atleast_2d(A), np.atleast_2d(S)
    tot = np.maximum(S2 + x, 1e-9)
    g = A2 * (np.power(tot, beta) + beta * x * np.power(tot, beta - 1))
    return g.mean(axis=0) - cost


def waterfill(A: np.ndarray, Q: float, beta: float, cap: np.ndarray | float = np.inf) -> np.ndarray:
    """自己就是全市場（S_other = 0）、只有總量與每日上限時的解析解。

    收益 Σ A_t x_t^(1+β) 的 KKT 條件：A_t (1+β) x_t^β = λ，
    所以 x_t = min(cap_t, (λ / (A_t (1+β)))^(1/β))，再用二分法找 λ 使 Σ x_t = Q。
    """
    caps = np.broadcast_to(np.asarray(cap, dtype=float), A.shape)
    if np.sum(caps) < Q:
        raise ValueError("每日上限加總小於總量，無可行解")

    def alloc(log_lam: float) -> np.ndarray:
        return np.minimum(caps, np.exp((log_lam - np.log(A * (1 + beta))) / beta))

    lo, hi = -50.0, 50.0  # λ 越大，x 越小
    for _ in range(200):
        mid = (lo + hi) / 2
        if alloc(mid).sum() > Q:
            lo = mid
        else:
            hi = mid
    x = alloc((lo + hi) / 2)
    return x * Q / x.sum()


def optimize_allocation(
    A: np.ndarray,
    S_other: np.ndarray,
    Q: float,
    beta: float,
    cap: np.ndarray | float = np.inf,
    cost: float = 0.0,
    *,
    available: np.ndarray | None = None,
    max_delay: int | None = None,
    equality: bool = True,
    x0: np.ndarray | None = None,
) -> AllocationResult:
    """情境 B：在總量與每日上限下，求期望收益最大的每日上岸量。

    Args:
        A: 需求函數的規模參數，``P_t = A_t · S_t^β``；形狀 (T,) 或 (K, T)（K 組情境，取期望）。
        S_other: 其他人（同業）的上岸量，形狀同 A；0 代表自己就是全市場。
        Q: 可上岸總量（配額或採購上限）。
        beta: 價格彈性，需介於 −1 與 0 之間。
        cap: 每日上限（例如標籤數 × 平均魚重、冷凍處理量）。
        cost: 每單位的變動成本。
        available: 每天新捕到、可以上岸的量（長度 T）。有給時加上「不能早於捕獲日上岸」：
            累計上岸 ≤ 累計捕獲。
        max_delay: 搭配 ``available``：每批魚最多延後幾天上岸（累計上岸 ≥ max_delay 天前的累計捕獲）。
        equality: True 時總量必須剛好等於 Q（反事實模擬用）；False 時 ≤ Q。
        x0: 起始值，預設平均分配。
    """
    if not -1 < beta < 0:
        raise ValueError("β 需介於 −1 與 0 之間，問題才是凹的")
    T = np.atleast_2d(A).shape[1]
    if available is None and equality and cost == 0 and np.ndim(A) == 1 and not np.any(S_other):
        x = waterfill(np.asarray(A, float), Q, beta, cap)
        return AllocationResult(x, revenue(x, A, S_other, beta), True, "closed-form water-filling")
    caps = np.broadcast_to(np.asarray(cap, dtype=float), (T,)).copy()
    bounds = [(0.0, c if np.isfinite(c) else None) for c in caps]
    if x0 is None:
        x0 = np.minimum(np.full(T, Q / T), np.where(np.isfinite(caps), caps, np.inf))

    cons: list[dict[str, object]] = [
        {"type": "eq" if equality else "ineq", "fun": lambda x: Q - x.sum(), "jac": lambda x: -np.ones(T)}
    ]
    if available is not None:
        cum_av = np.cumsum(available)
        # 最後一列（總量）已由總量限制處理，重複寫會讓 SLSQP 判定限制互相矛盾
        L = np.tril(np.ones((T, T)))[:-1]
        cons.append({"type": "ineq", "fun": lambda x: cum_av[:-1] - L @ x, "jac": lambda x: -L})
        if max_delay is not None and max_delay > 0:
            lagged = np.concatenate([np.zeros(max_delay), cum_av[:-max_delay]])[:-1]
            keep = lagged > 0  # 前 k 天的下限為 0，不必寫
            Lk, lk = L[keep], lagged[keep]
            cons.append({"type": "ineq", "fun": lambda x: Lk @ x - lk, "jac": lambda x: Lk})
        if not np.all(np.cumsum(x0) <= cum_av + 1e-6):
            x0 = np.asarray(available, dtype=float).copy()  # 實際的上岸安排一定可行

    # 目標函數縮放到 1 左右，SLSQP 的線搜尋才穩定
    scale = max(abs(revenue(x0, A, S_other, beta, cost)), 1e-9)
    res = minimize(
        lambda x: -revenue(x, A, S_other, beta, cost) / scale,
        x0,
        jac=lambda x: -_revenue_grad(x, A, S_other, beta, cost) / scale,
        bounds=bounds,
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    x = np.clip(res.x, 0, None)
    return AllocationResult(x, revenue(x, A, S_other, beta, cost), bool(res.success), str(res.message))
