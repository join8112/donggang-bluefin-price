"""第 3 到 5 階段：價格模型、上岸量預測、最佳化。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bluefin import eda
from bluefin.optimize import (
    VesselParams,
    optimize_allocation,
    plan_single_vessel,
    revenue,
    waterfill,
)

# ---------------------------------------------------------------------------
# 最佳化（不需要資料）
# ---------------------------------------------------------------------------
BETA = -0.2


def test_equal_A_gives_equal_split() -> None:
    A = np.full(5, 100.0)
    res = optimize_allocation(A, np.full(5, 10.0), Q=20, beta=BETA, equality=True)
    assert res.success
    assert np.allclose(res.x, 4.0, atol=1e-3)


def test_higher_demand_day_gets_more() -> None:
    A = np.array([100.0, 200.0, 100.0])
    res = optimize_allocation(A, np.full(3, 10.0), Q=15, beta=BETA)
    assert res.x[1] > res.x[0] and res.x[0] == pytest.approx(res.x[2], rel=1e-3)


def test_waterfill_matches_kkt_and_caps() -> None:
    A = np.array([300.0, 200.0, 100.0, 50.0])
    x = waterfill(A, Q=100, beta=BETA, cap=40)
    assert x.sum() == pytest.approx(100)
    assert (x <= 40 + 1e-6).all()
    free = x < 40 - 1e-6
    marginal = A[free] * (1 + BETA) * x[free] ** BETA
    assert np.allclose(marginal, marginal[0], rtol=1e-4)


def test_delay_constraints_respected() -> None:
    S = np.array([10.0, 50.0, 5.0, 40.0, 5.0])
    A = np.array([500.0, 300.0, 400.0, 250.0, 300.0])
    zero = np.zeros_like(S)
    actual = revenue(S, A, zero, BETA)
    res = optimize_allocation(A, zero, S.sum(), BETA, cap=S.max(), available=S, max_delay=1)
    cum_x, cum_s = np.cumsum(res.x), np.cumsum(S)
    assert (cum_x <= cum_s + 1e-6).all()  # 不能早於捕獲
    assert (cum_x[1:] >= cum_s[:-1] - 1e-6).all()  # 最多延後 1 天
    assert res.revenue >= actual - 1e-6


def test_beta_must_be_in_range() -> None:
    with pytest.raises(ValueError):
        optimize_allocation(np.ones(3), np.ones(3), 1.0, beta=-1.5)


def test_single_vessel_prefers_higher_net_revenue() -> None:
    outlook = pd.DataFrame({"h": [1, 2, 3], "price_mean": [300.0, 400.0, 405.0]})
    plan = plan_single_vessel(outlook, VesselParams(tags=10, avg_fish_kg=200, daily_cost=10_000, daily_decay=0.02))
    assert plan.loc[plan["recommended"], "h"].item() == 2
    # 明天：10 尾 × 200 公斤 × 300 元
    assert plan.loc[0, "expected_revenue"] == pytest.approx(600_000)


# ---------------------------------------------------------------------------
# 模型（需要每日面板）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    if not eda.PANEL_PATH.exists():
        pytest.skip("尚未產生 data/processed/daily_panel.parquet")
    from bluefin import price_model as pm

    return pm.model_frame()


def test_price_elasticity_negative(frame: pd.DataFrame) -> None:
    from bluefin import price_model as pm

    table, _ = pm.ols_specs(frame)
    base = table.loc["基準 OLS"]
    assert -0.3 < base["beta"] < 0 and base["hi"] < 0
    assert pm.recent_elasticity(frame).hi < 0


def test_price_backtest_beats_naive(frame: pd.DataFrame) -> None:
    from bluefin import price_model as pm

    summary = pm.backtest_summary(pm.backtest(frame, range(2022, 2027)))
    assert summary.loc["lgbm", "rmse_log"] < summary.loc["naive", "rmse_log"]
    assert summary.loc["ols", "rmse_log"] < summary.loc["naive", "rmse_log"]


def test_supply_backtest_beats_ma7(frame: pd.DataFrame) -> None:
    from bluefin import supply_model as sm

    ff = sm.forecast_frame()
    bt = sm.backtest(ff, range(2020, 2024))
    s = sm.backtest_summary(bt)
    for h in sm.HORIZONS:
        assert s.loc[(h, "lgbm"), "pinball_kg"] < s.loc[(h, "ma7"), "pinball_kg"]


def test_counterfactual_actual_reproduces_and_delay_monotone(frame: pd.DataFrame) -> None:
    from bluefin import backtest as bt

    cf = bt.counterfactual(frame, 2024, -0.21).set_index("scenario")["change_pct"]
    assert cf["實際"] == pytest.approx(0, abs=1e-9)
    assert 0 <= cf["最佳（最多延後 1 天）"] <= cf["最佳（最多延後 2 天）"] <= cf["最佳（最多延後 3 天）"]
    assert cf["最佳（最多延後 3 天）"] <= cf["最佳（不限延後）"]
    assert cf["平均攤平"] <= cf["最佳（不限延後）"]
