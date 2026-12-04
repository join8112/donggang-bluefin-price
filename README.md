# 東港太平洋黑鮪價格預測與上岸量最佳化

用公開的批發市場行情資料，估計黑鮪上岸量對拍賣價格的影響、預測近期上岸量，並在配額與標籤限制下模擬收益最大的上岸安排。完整規格見 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

> 進度：第 1 階段（抓取與清理）進行中。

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

`tests/fixtures/` 內附 2024 年東港的資料表樣本，沒有原始檔時測試會改用它。

## English summary

Portfolio project modelling Pacific bluefin tuna auction prices at Donggang, Taiwan, using public daily wholesale-market data: price elasticity of supply, short-term landing forecasts, and landing-schedule optimisation under quota and tag constraints.
