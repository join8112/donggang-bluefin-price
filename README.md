# 東港太平洋黑鮪價格預測與上岸量最佳化

用公開的批發市場行情資料，估計黑鮪上岸量對拍賣價格的影響、預測近期上岸量，並在配額與標籤限制下模擬收益最大的上岸安排。完整規格見 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

> 進度：第 1 階段（抓取與清理）、第 2 階段（探索性分析）完成。

## 資料來源

- 漁業署「漁產品批發市場交易行情站」：https://efish.fa.gov.tw/efish/statistics/reportmap.htm
  （指定市場指定品種行情（多日））。請遵守網站與政府資料開放授權條款。

## 快速開始

```bash
pip install -r requirements.txt
pip install -e .
python -m bluefin.fetch_efish --years 2000-2026 --markets F916 F270 F936 --pids 2114
python -m bluefin.clean      # 產出 data/processed/daily_panel.parquet
pytest
```

抓取程式每次請求間隔 2 到 3 秒，已抓過的年份不重抓（當年度除外）。原始 HTML 存在 `data/raw/efish/`（不進版控），解析結果存在 `data/interim/efish/`。

> efish 會擋海外 IP 的連線，雲端環境可能抓不到，請在台灣的網路下執行抓取。

`bluefin.clean` 把三個市場合併成每天一列的面板（3 到 8 月，沒交易的日子補 0），並加上全市場供給、第一鮪旗標、季內天數、累計量與配額使用比例、月相與農曆日、天氣與備註關鍵字旗標，以及從備註解析出的尾數與平均魚重（`avg_fish_kg_*`，作為品質的代理變數；沒有尾數資料的市場不計入，涵蓋率見 `fish_count_coverage`）。

## 資料概況（第 1 階段）

- efish 太平洋黑鮪（2114）資料從 2000 年起三個市場都有（2000 年也是查詢起點）。面板 2000–2026 年共 3,545 天；3 到 8 月以外的零星交易 53 筆（7.2 公噸）不納入。
- 2026 年三市場合計 2,274 噸，與當年國內配額 2,900 噸同一量級。
- 尾數與平均魚重來自備註文字，寫法因市場、年代不同，解析涵蓋率（有尾數的交易量占比）2000 年約 5%、2001 年約 41%，2002 年起大多在 90% 以上（蘇澳 2012、2014 年較低）。東港 2003 年起各年解析出的尾數合計與季末累計相差 2% 以內（2018 年除外）。使用平均魚重時請搭配 `fish_count_coverage`。

`tests/fixtures/` 內附 2024 年東港的資料表樣本，沒有原始檔時測試會改用它。

## 探索性分析（第 2 階段）

`notebooks/01_eda.ipynb` 可從頭執行（`jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb`），圖存在 `reports/figures/`。分析期間為 2002–2026 年（2000、2001 年備註幾乎沒有尾數，先不使用）。結論見 notebook 最後一節，重點：

- 季內時間是價格最大的單一因素：季初比季末高約 4 到 5 倍。不控制季內天數時，單日量價斜率會被低估。
- 控制季內天數後，各年量價斜率中位數約 -0.16，2020 年後大多在 -0.2 以下。
- 年度均價和平均魚重高度相關（約 0.88），魚重 2012 年約 263 公斤、2026 年約 167 公斤。
- 月相影響上岸量（滿月後日量約為新月前後的 2 倍），對價格影響很小，可作為第 3 階段的工具變數候選。

## English summary

Portfolio project modelling Pacific bluefin tuna auction prices at Donggang, Taiwan, using public daily wholesale-market data: price elasticity of supply, short-term landing forecasts, and landing-schedule optimisation under quota and tag constraints.
