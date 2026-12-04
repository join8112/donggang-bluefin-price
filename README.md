# 東港太平洋黑鮪價格預測與上岸量最佳化

用公開的批發市場行情資料回答一個問題：**根據當天與近期的黑鮪上岸量，以及配額、標籤的限制，什麼時候進港、上岸多少魚，可以讓收益最大？**

專案分成三部分：價格模型（上岸量對拍賣價格的影響）、上岸量預測（未來 1 到 3 天）、最佳化與反事實模擬。完整規格見 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

## 重點結果

| 問題 | 結果 |
|---|---|
| 上岸量多 10%，價格低多少？ | 整體來看約低 **1.2%**。2020 年後上岸量大增，影響變大，約低 **2.1%**。 |
| 什麼最影響價格？ | **漁季進行到哪裡**。同樣的量，季初的價格是季末的 4 到 5 倍。如果不把這點考慮進去，會誤以為上岸量多寡對價格沒什麼影響。 |
| 魚的大小有影響嗎？ | 有。魚的平均重量多 10%，價格約高 3.7%。平均魚重從 2012 年約 263 公斤，一路降到 2026 年約 167 公斤。 |
| 能預測明天的上岸量嗎？ | 可以，但只比簡單方法好一些。用前 7 天平均來猜，平均差 4.4 噸；模型平均差 3.6 噸，15 個漁季中有 11 季比較準。 |
| 2024 年如果把上岸量分散開來，能多賺多少？ | 不多。如果魚最多只能晚 1 到 3 天上岸，2024 年總收益約多 **1.8% 到 3.7%**（約 950 萬到 1,900 萬元），2025 年只多約 0.6%。 |
| 單一漁船該等價格好一點再進港嗎？ | **不建議。** 照模型預測「過幾天價格會更好」而延後進港，回測 2024、2025 年，收益反而比有魚就回港少 6% 到 10%。等一兩天頂多多賺幾個百分點，但價格預測本身的誤差比這還大，再加上油錢和魚貨品質下降，等待不划算。 |

> 表中的百分比是統計模型估計出來的平均效果，詳細數字與信賴區間見下方「結果」一節。

![各漁季每日上岸量與價格](reports/figures/season_series.png)

## 資料

| 來源 | 內容 | 用途 |
|---|---|---|
| 漁業署「漁產品批發市場交易行情站」[指定市場指定品種行情（多日）](https://efish.fa.gov.tw/efish/statistics/daymultidayonemarketonefish.htm) | 太平洋黑鮪（品種代碼 2114）在東港、蘇澳、新港三個生產地市場的每日上、中、下價、交易量、平均價、天氣、備註 | 主要資料，2000–2026 年 |
| `config/season_rules.yaml`（手動整理） | 國際與國內配額、標籤數、停捕日、第一鮪拍賣日；每個數字都附來源網址，查不到的留空 | 配額使用比例、停捕旗標、第一鮪排除 |

- 每日面板 `data/processed/daily_panel.parquet`：3 到 8 月每天一列（沒有交易的日子補 0），含三個市場的量價、全市場供給、第一鮪旗標、季內天數、累計量與配額使用比例、月相與農曆日、天氣與備註關鍵字。
- **平均魚重**：efish 只有每日總公斤數，沒有尾數。尾數從備註文字解析（`src/bluefin/remarks.py`），寫法因市場與年代不同。東港 2003–2026 年（2018 年除外）解析出的尾數合計與季末累計相差 2% 以內。2000、2001 年備註幾乎沒有尾數，**分析從 2002 年開始**。
- efish 會擋海外 IP 的連線，雲端環境抓不到，需要在台灣的網路下執行抓取。每次請求間隔 2 到 3 秒。
- 資料使用請遵守網站與政府資料開放授權條款。

## 方法

### 價格模型（M1，`notebooks/02_price_model.ipynb`）

```math
\log P_t = \alpha_s + \beta \log S_t + \delta_1 \log(1+S_{t-1}) + \delta_2 \log(1+S_{t-2}) + \gamma_1 d_t + \gamma_2 d_t^2 + \eta_{w(t)} + \theta R_t + \varepsilon_t
```

- $`P_t`$：東港平均價（排除第一鮪日）；$`S_t`$：三市場合計當日交易量；$`d_t`$：季內天數；$`\eta_{w(t)}`$：星期幾；$`R_t`$：是否下雨。
- $`\alpha_s`$ 是年份固定效果，吸收各年需求水準、關稅、疫情等差異。
- OLS 用 HAC（Newey-West）標準誤；另估分時期的 β、加入平均魚重、加入配額使用比例的版本。
- **2SLS**：漁民會挑價格好的時候進港，所以供給可能不是外生的。工具變數用月相（影響黑鮪浮游與漁獲）與天氣（影響出海）。
- 預測版本不放年份固定效果（測試季的固定效果未知），改放前一個交易日的價格；另做 LightGBM 比較。

![價格彈性估計](reports/figures/price_elasticity.png)

**工具變數的有效性與限制。** 全期間只用月相時第一階段 F 約 11，剛過弱工具變數的門檻，β ≈ -0.14 但信賴區間包含 0；加入天氣後 F 約 46，β ≈ -0.09。2020–2026 年子樣本的 F 只有 2 到 6。全期間的過度識別檢定拒絕，表示月相或天氣可能也透過其他管道影響價格（例如滿月前後的漁獲組成、雨天的買氣），排除限制不完全成立。所以 2SLS 只當作佐證：方向和量級與 OLS 一致，沒有證據顯示 OLS 嚴重偏誤，後續最佳化用 OLS 的估計。

### 上岸量預測（M2，`notebooks/03_supply_forecast.ipynb`）

- 目標：未來 1、2、3 天的全市場日交易量，輸出 10%、50%、90% 分位數。
- 基準：前 7 天平均、去年同期。模型：兩段式負二項 GLM（Logit 判斷有沒有交易＋負二項估計量）、LightGBM 分位數迴歸。
- 特徵：前幾天的量與移動平均、季內累計量、配額使用比例、季內天數、月相、是否已停捕、星期日、2025 年起的標籤規則。

![2024 年明日上岸量預測](reports/figures/supply_forecast_2024.png)

### 最佳化（`notebooks/04_optimization.ipynb`）

- **情境 A：單一漁船（價格接受者）**：用 M2 的上岸量分位數帶進 M1，得到未來 1 到 3 天的價格展望，比較各進港日的期望收益（扣除每天的成本與品質折損）。
- **情境 B：會影響價格的船隊或收購商**：在總量與每日上限下，決定每天上岸多少，式子如下。

```math
\max_{x_1,\dots,x_T} \; \sum_{t=1}^{T} \Big[ A_t \, x_t \, (S_t + x_t)^{\beta} - c \, x_t \Big]
\quad \text{s.t.} \quad \sum_{t=1}^{T} x_t \le Q, \qquad 0 \le x_t \le \bar{x}_t
```

$`x_t`$ 是自己第 $`t`$ 天的上岸量，$`S_t`$ 是同業上岸量，$`c`$ 是每公斤成本，$`Q`$ 是可用配額或採購上限，$`\bar{x}_t`$ 是每日上限（例如標籤數 × 平均魚重、冷凍處理量）。需求函數為 $`P_t = A_t S_t^{\beta}`$。當 $`-1 < \beta < 0`$ 時目標函數是凹的，有唯一最佳解，用 SLSQP 求解；$`S_t`$ 用 M2 的分位數當作多組情境，每天收盤後重算（滾動式規劃）。

- **反事實模擬**：2024、2025 年總量不變，把上岸量重新分配到各交易日。令 $`A_t = P_t^{\text{actual}} / (S_t^{\text{actual}})^{\beta}`$，所以實際安排會完全重現實際收益。比較「平均攤平」、「最多延後 k 個交易日」（魚不能比實際更早上岸）、「不限延後」。

![2024 年反事實](reports/figures/counterfactual_2024.png)

### 驗證

不隨機切分資料。一律「逐季往後」回測：用測試季之前的所有季訓練，測試 2012–2026 年每一季，並報告各季誤差，觀察 2025 年標籤制、2026 年單航次標籤等規則改變後模型是否變差。

## 結果

**價格模型。**

| 設定 | β | 95% 信賴區間 |
|---|---|---|
| 基準 OLS（2002–2026） | -0.117 | -0.137 到 -0.098 |
| 加平均魚重 | -0.114 | -0.133 到 -0.095 |
| 2002–2009 年 | -0.103 | -0.131 到 -0.076 |
| 2010–2019 年 | -0.059 | -0.091 到 -0.028 |
| 2020–2026 年 | -0.172 | -0.206 到 -0.138 |
| 只用 2020–2026 年資料（給最佳化用） | -0.212 | -0.256 到 -0.168 |

彈性在資源低谷的 2010 年代最小，2020 年後量大增時變大：量越大，市場越難消化。價格預測的逐季回測中，LightGBM 有 14 季、OLS 有 13 季的誤差低於「前一交易日價格」基準（平均 log RMSE 0.23、0.24 vs 0.26）。

**上岸量預測。** LightGBM 在明天、後天、大後天的預測分別有 11、13、13 季勝過 7 天平均；10%–90% 區間的實際涵蓋率約 72%，偏窄。兩段式負二項的區間涵蓋率最好（約 87%），但點預測不如 7 天平均。2024、2025 年停捕前集中上岸，誤差明顯變大。

**反事實模擬（β = -0.21，括號內為 β 信賴區間上下限）。**

| 情境 | 2024 年 | 2025 年 |
|---|---|---|
| 最多延後 1 個交易日 | +1.8%（+1.6% 到 +2.1%） | +0.6%（+0.5% 到 +0.7%） |
| 最多延後 2 個交易日 | +2.9%（+2.5% 到 +3.5%） | +0.6% |
| 最多延後 3 個交易日 | +3.7%（+3.1% 到 +4.3%） | +0.6% |
| 平均攤平（理論值） | +25%（+21% 到 +30%） | +46%（+39% 到 +54%） |

「平均攤平」的數字大，是因為它把季末的魚搬到季初高價的日子，但那時魚根本還沒捕到；季初價格高主要來自季節性，不是因為量少。實際可行的調整（延後幾天上岸）只能多賺幾個百分點。2025 年價格幾乎整季一路下跌，延後的好處被下跌抵銷。

**這是用模型估計的反事實，不是實際可達成的保證。**

## 限制

- **只用公開的每日彙總資料。** 沒有每尾魚的重量、等級和得標價，模型無法分辨品質差異；平均魚重是從備註文字推出來的代理變數。如果有個別拍賣資料，可以把價格模型改成「每尾魚」層級，直接控制魚重、脂肪等級與鮮度，彈性估計會更乾淨，也能模擬「只上岸大魚」之類的策略。
- **樣本小**：每季約 50 到 80 個交易日，模型刻意保持簡單、沒有大量調參。
- **未量化的因素**：承銷端冷凍處理能力（2024 年價格下跌時，地方政府指出承銷商的超低溫冷凍設備不足）、日本需求、匯率、關稅。目前用年份固定效果部分吸收。
- **工具變數偏弱**，排除限制也可能不成立（見上方說明）。
- **反事實模擬的假設**：各市場價格與東港同步變動、延後上岸不額外折損品質、同業不會跟著調整。實際上如果所有船都延後，彈性和價格路徑都會改變。
- **規則年年在變**：2024 年起配額提前用完而停捕，2025 年起標籤管理，2026 年單航次標籤。新規則下只有 2 到 3 季資料，模型對新規則的掌握有限。
- 只用公開資料，不使用任何受使用限制的漁獲日誌、船位或個別漁船資料。

## 快速開始

```bash
pip install -r requirements.txt
pip install -e .
python -m bluefin.fetch_efish --years 2000-2026 --markets F916 F270 F936 --pids 2114   # 需在台灣的網路下執行
python -m bluefin.clean                                                                 # 產出 data/processed/daily_panel.parquet
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

repo 已附上解析後的 `data/interim/efish/*.csv` 與 `daily_panel.parquet`，不抓資料也能直接跑模型與 notebook。

## 專案結構

```
config/season_rules.yaml      漁季規則與配額（每個數字附來源）
data/interim/efish/           各市場、各年度解析結果（CSV）
data/processed/               每日面板 daily_panel.parquet
src/bluefin/
  fetch_efish.py              抓取與解析 efish
  remarks.py                  從備註解析尾數與平均魚重
  clean.py, features.py       清理、合併、特徵
  eda.py, figures.py          彙總表與圖
  price_model.py              M1 價格模型（OLS、2SLS、回測）
  supply_model.py             M2 上岸量預測（分位數、回測）
  optimize.py                 情境 A、B 的最佳化
  backtest.py                 價格展望、情境 A 歷史回測、反事實模擬
notebooks/01–04               探索性分析、價格模型、上岸量預測、最佳化
reports/figures/              圖
tests/                        pytest（含規格第 4 節的健全性檢查）
```

## English summary

Portfolio project on Pacific bluefin tuna auctions at Donggang, Taiwan, using only public daily wholesale-market data (Fisheries Agency efish, 2002–2026, three landing markets). Average fish weight, used as a quality proxy, is parsed from free-text market remarks.

- **Price model:** log price on log total landings with season fixed effects, season-day polynomial and HAC errors. Elasticity is about -0.12 overall and about -0.21 since 2020; time within the season is the dominant price driver. 2SLS with moon phase and weather as instruments agrees in sign and size, but the instruments are weak in recent years and fail over-identification tests.
- **Landing forecasts:** LightGBM quantile regression beats a 7-day moving average in most rolling-origin test seasons for 1–3 day horizons; intervals are somewhat too narrow.
- **Optimization:** a price-taker vessel model and a concave fleet allocation problem solved with SLSQP. Counterfactuals for 2024–2025 show that feasible smoothing (delaying landings by 1–3 trading days) would have raised revenue by about 0.6–3.7%. Naive "flattening" looks far larger only because it moves fish into early-season days before they were caught.
- **Validation:** all evaluation is rolling by season; no random splits.
