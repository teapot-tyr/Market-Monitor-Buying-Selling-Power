# Retail Flow & Buying Power Monitor

Daily multi-frequency market structure, fund flow, positioning, household liquidity/leverage, macro credit, and news-sentiment monitor orchestrated by [`main.py`](main.py). Each sub-module manages its own incremental updates via [`util/updating_utils.py`](util/updating_utils.py) without overwriting existing history, separates raw data pulls (`inputs/data/`) from derived indicators (`outputs/`), and loads static catalogs and endpoints from external JSON configs inside [`data_source_tool/`](data_source_tool/).

For complete **field-name descriptions, data-source mappings, ticker/contract universes, and readable formulas**, see [`methodology.docx`](methodology.docx). Run the pipeline via `python main.py --config pipeline_config.sample.json` (or target a single block with `--block <name>`).

---

## Project Structure

```text
repo/
├── main.py                                  # Orchestrator only (parses config & delegates .run())
├── config_parser.py                         # JSON pipeline config parser & typed module configs
├── pipeline_config.sample.json              # Sample pipeline configuration template
├── methodology.docx                         # Full field dictionary, universes & readable formulas
├── fred_series_descriptions.txt             # Detailed FRED series descriptions
│
├── util/                                    # Shared utility modules
│   ├── __init__.py
│   ├── updating_utils.py                    # Shared incremental merge & persistence helpers
│   └── math_tools.py                        # Shared rolling z-score, return & volatility operators
│
├── module/                                  # Domain Monitor Modules
│   ├── __init__.py
│   ├── etf_market_daily.py                  # Daily per-ETF/index metrics, group aggregates & spreads
│   ├── etf_flow_daily.py                    # Daily primary ETF creation/redemption flows (cash / non-cash)
│   ├── fred_index_daily.py                  # Daily FRED liquidity (RRP / net liquidity) & index series
│   ├── fred_fed_banking_money_supply.py     # Fed H.4.1, H.8 banking, SLOOS & H.6 M2 money supply
│   ├── fred_household_liquidity_leverage.py # Retail MMFs, G.19 credit, debt service & delinquencies
│   ├── fred_household_investment.py         # Z.1 household balance sheet, equities & cash ratios
│   ├── finra_monthly_margin_and_cash.py     # FINRA monthly margin debit & free-credit statistics
│   ├── finra_daily_short_sale_volume.py     # FINRA daily Reg SHO short-sale volume & ratios
│   ├── ici_fund_flows.py                    # ICI mutual fund, ETF & weekly MMF flows / TNA
│   ├── tradition_rss_news_sentiment.py      # Traditional RSS headline count & lexicon polarity
│   ├── sentiment_attention_monitor.py       # Underlying RSS sentiment helper
│   ├── index_vwap_calculator.py             # Index, ETF & top-30 constituent daily VWAP
│   ├── cftc_cot_monitor.py                  # CFTC TFF & Disaggregated COT positioning monitor
│   ├── news_threads_analyzer.py             # Multi-model sentiment scoring & daily NSSI
│   ├── occ_option_positioning.py            # OCC options daily & expiration positioning summary
│   └── pension_rebalancing.py               # Pension Z.1 holdings & rebalancing pressure monitor
│
├── data_source_tool/                        # Standalone Data-Pull Tools & External Static JSON Configs
│   ├── __init__.py
│   ├── yfinance_data_source.py              # Yahoo Finance OHLCV, close/volume & shares history
│   ├── holdings_data_source.py              # Index/ETF top-N constituents & SEC Rule 6c-11 shares
│   ├── fed_data_source.py                   # St. Louis Fed FRED API series fetcher
│   ├── finra_data_source.py                 # FINRA margin workbook & daily Reg SHO files
│   ├── ici_data_source.py                   # ICI mutual fund, ETF & MMF Excel workbooks
│   ├── cftc_data_pull.py                    # CFTC Socrata API positioning fetcher
│   ├── crawl4ai_news_threads_crawler.py     # Web/RSS/keyword crawler & Parquet history store
│   ├── occ_data_source.py                   # OCC options data fetcher
│   ├── ppd_data_source.py                   # Public Plans Data fetcher
│   ├── sec_pension_data_source.py           # SEC pension data fetcher
│   ├── etf_mapping.json                     # 52 ETFs + 6 index symbols (group & C/R mode)
│   ├── index_mapping.json                   # 7 tracked VWAP index/ETF benchmarks
│   ├── cftc_contract_mapping.json           # CFTC contract codes & metadata
│   ├── occ_option_mapping.json              # OCC option symbol mapping
│   ├── pension_rebalancing_mapping.json     # Pension rebalancing mapping
│   ├── news_threads_sources.json            # News, thread & search engine catalog
│   └── *_source_config.json                 # Endpoints, credentials & pull settings per tool
│
├── tests/                                   # Unit test suites (*test.py)
│   ├── __init__.py
│   ├── pipeline_config_test.py              # Pipeline config & modular runner tests
│   ├── index_vwap_test.py                   # VWAP calculation tests
│   ├── cftc_cot_monitor_test.py             # CFTC COT monitor tests
│   ├── crawl4ai_news_threads_crawler_test.py
│   ├── news_threads_analyzer_test.py
│   ├── occ_option_positioning_test.py
│   └── pension_rebalancing_test.py
│
├── inputs/data/                         # Raw cached source CSVs managed by data-pull tools
└── outputs/                             # Derived monitor CSVs, Parquet stores, archives & logs
```

---

## Working Stream Diagram

```mermaid
flowchart TD
    CFG["Pipeline JSON Config\n(pipeline_config.sample.json)"] --> PARSER["config_parser.py"]
    MAPS["External Static Configs\n(data_source_tool/*_mapping.json,\n*_source_config.json, news_threads_sources.json)"] -.-> TOOLS
    MAPS -.-> MODS

    PARSER --> MAIN["main.py\n(Orchestrator Only)"]

    subgraph MODS["Domain Monitor Modules (.run)"]
        direction LR
        ETF["ETF Market & Flows\n(etf_market_daily,\netf_flow_daily)"]
        FRED["FRED Macro & Liquidity\n(fred_index_daily, fed_banking,\nhh_liquidity, hh_investment)"]
        FLOW["FINRA & ICI\n(finra_margin, finra_short,\nici_fund_flows)"]
        POS["VWAP, CFTC, OCC\n& Pension Modules"]
        NEWS["Sentiment & News\n(tradition_rss,\nnews_threads_analyzer)"]
    end

    MAIN --> MODS

    subgraph TOOLS["data_source_tool/ (Pull & Crawl Tools)"]
        direction LR
        T1["yfinance / holdings\n_data_source.py"]
        T2["fed / finra / ici\n_data_source.py"]
        T3["cftc_data_pull.py\nocc / ppd / sec_pension"]
        T4["crawl4ai_news_\nthreads_crawler.py"]
    end

    MODS --> TOOLS
    TOOLS --> RAW["Raw Source Store\n(inputs/data/*.csv,\ncrawl4ai_items_history.parquet)"]
    RAW --> CALC["Derived Math & Signals\n(util/math_tools.py)"]
    CALC --> MERGE["Incremental Merge & Save\n(util/updating_utils.py:\nuses previous_output_path if present)"]
    MERGE --> OUT["Derived Outputs\n(outputs/*.csv, *.parquet, *.log)"]
```
