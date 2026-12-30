# Market Flow & Buying/Selling Power Monitor

Daily multi-frequency market structure, fund flow, positioning, household liquidity/leverage, macro credit, and news-sentiment monitor orchestrated by [`main.py`](main.py). Each sub-module manages its own incremental updates via [`updating_utils.py`](updating_utils.py) without overwriting existing history, separates raw data pulls (`inputs/data/`) from derived indicators (`outputs/`), and loads static catalogs and endpoints from external JSON configs.

For complete **field-name descriptions, data-source mappings, ticker/contract universes, and readable formulas**, see [`methodology.pdf`](methodology.pdf). Run the pipeline via `python main.py --config pipeline_config.json` (or target a single block with `--block <name>`).

---

## Project Structure
```text
repo/
├── main.py                              # Orchestrator only (parses config & delegates .run())
├── config_parser.py                     # JSON pipeline config parser & typed module configs
├── updating_utils.py                    # Shared incremental merge & persistence helpers
├── math_tools.py                        # Shared rolling z-score, return & volatility operators
├── pipeline_config.json                 # pipeline configuration template
├── methodology.pdf                      # Full field dictionary, universes & readable formulas
│
├── Domain Monitor Modules
│   ├── etf_market_daily.py              # Daily per-ETF/index metrics, group aggregates & spreads
│   ├── etf_flow_daily.py                # Daily primary ETF creation/redemption flows (cash / non-cash)
│   ├── fred_index_daily.py              # Daily FRED liquidity (RRP / net liquidity) & index series
│   ├── fred_fed_banking_money_supply.py # Fed H.4.1, H.8 banking, SLOOS & H.6 M2 money supply
│   ├── fred_household_liquidity_leverage.py # Retail MMFs, G.19 credit, debt service & delinquencies
│   ├── fred_household_investment.py     # Z.1 household balance sheet, equities & cash ratios
│   ├── finra_monthly_margin_and_cash.py # FINRA monthly margin debit & free-credit statistics
│   ├── finra_daily_short_sale_volume.py # FINRA daily Reg SHO short-sale volume & ratios
│   ├── ici_fund_flows.py                # ICI mutual fund, ETF & weekly MMF flows / TNA
│   ├── tradition_rss_news_sentiment.py  # Traditional RSS headline count & lexicon polarity
│   ├── sentiment_attention_monitor.py   # Underlying RSS sentiment helper
│   ├── index_vwap_calculator.py         # Index, ETF & top-30 constituent daily VWAP
│   ├── cftc_cot_monitor.py              # CFTC TFF & Disaggregated COT positioning monitor
│   ├── news_threads_analyzer.py         # Multi-model sentiment scoring & daily NSSI
│   ├── occ_option_positioning.py        # OCC options daily & expiration positioning summary
│   └── pension_rebalancing.py           # Pension Z.1 holdings & rebalancing pressure monitor
│
├── Standalone Data-Pull & Crawling Tools
│   ├── yfinance_data_source.py          # Yahoo Finance OHLCV, close/volume & shares history
│   ├── holdings_data_source.py          # Index/ETF top-N constituents & SEC Rule 6c-11 shares
│   ├── fed_data_source.py               # St. Louis Fed FRED API series fetcher
│   ├── finra_data_source.py             # FINRA margin workbook & daily Reg SHO files
│   ├── ici_data_source.py               # ICI mutual fund, ETF & MMF Excel workbooks
│   ├── cftc_data_pull.py                # CFTC Socrata API positioning fetcher
│   ├── crawl4ai_news_threads_crawler.py # Web/RSS/keyword crawler & Parquet history store
│   ├── occ_data_source.py               # OCC options data fetcher
│   ├── ppd_data_source.py               # Public Plans Data fetcher
│   └── sec_pension_data_source.py       # SEC pension data fetcher
│
├── External Static Configs & Mappings
│   ├── etf_mapping.json                 # 52 ETFs + 6 index symbols (group & C/R mode)
│   ├── index_mapping.json               # 7 tracked VWAP index/ETF benchmarks
│   ├── cftc_contract_mapping.json       # CFTC contract codes & metadata
│   ├── occ_option_mapping.json          # OCC option symbol mapping
│   ├── pension_rebalancing_mapping.json # Pension rebalancing mapping
│   ├── news_threads_sources.json        # News, thread & search engine catalog
│   ├── *_source_config.json             # Endpoints, credentials & pull settings per tool
│   └── fred_series_descriptions.txt     # Detailed FRED series descriptions
│
│
├── inputs/data/                         # Raw cached source CSVs managed by data-pull tools
└── outputs/                             # Derived monitor CSVs, Parquet stores, archives & logs
```

---
