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
python -m bluefin.fetch_efish --years 2024 --markets F916 --pids 2114
pytest
```

抓取程式每次請求間隔 2 到 3 秒，已抓過的年份不重抓（當年度除外）。原始 HTML 存在 `data/raw/efish/`（不進版控），解析結果存在 `data/interim/efish/`。

`tests/fixtures/` 內附 2024 年東港的資料表樣本，沒有原始檔時測試會改用它。

## English summary

Portfolio project modelling Pacific bluefin tuna auction prices at Donggang, Taiwan, using public daily wholesale-market data: price elasticity of supply, short-term landing forecasts, and landing-schedule optimisation under quota and tag constraints.
