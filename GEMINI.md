---
description: Workspace-only basic design principles for the d:\school\projects\repo quantitative flow & liquidity monitor project.
---

# Repository Basic Design Principles (`repo/`)

Always follow these principles when working in `d:\school\projects\repo`:

1. **`main.py` is an orchestrator only**:
   - `main.py` parses pipeline JSON via `config_parser.py` and delegates execution by passing config objects to each sub-module's `.run()`.
   - Never inspect output files, filter data, or write outputs directly inside `main.py`.

2. **Self-contained incremental updates without overwriting (`previous_output_path`)**:
   - Sub-modules (`etf_market_daily`, `etf_flow_daily`, `fred_*`, `finra_*`, `ici_fund_flows`, `tradition_rss_news_sentiment`, `IndexVWAPCalculator`, `CFTCCOTMonitor`, `NewsThreadsAnalyzer`) and standalone data-pull tools manage their own persistence and updates via `updating_utils.py`.
   - Whenever a configured `previous_output_path` / `previous_output_paths` file exists on disk, update and merge incrementally without overwriting—filling date gaps and ignoring restrictive `start_date` during updates with available data.
   - Do not add separate `incremental` boolean config flags; existence of the configured previous output file drives update vs. fresh creation independently per output file.

3. **Standalone data-pull tools manage raw source data (`inputs/data/`)**:
   - Keep raw data retrieval separated from derived indicator math.
   - Data-pull tools (`finra_data_source.py`, `ici_data_source.py`, `yfinance_data_source.py`, `holdings_data_source.py`, `fed_data_source.py`, `cftc_data_pull.py`) manage direct source caches/CSVs under `inputs/data/`; downstream sub-modules compute derived series and output tables.

4. **Externalized static configs & zero dead options**:
   - Static tool settings, endpoints, URLs, credentials, and catalogs belong in external JSON configs (`*_source_config.json`, `*_mapping.json`), not hardcoded as fallback constants in Python.
   - Whenever a config option is deleted or moved, remove all code paths, parser keys, and references to it across the entire codebase.

5. **Strict test isolation (no test-only plumbing in production code)**:
   - Never add test-only constructor/runner injection parameters (such as `*_source`, `fred_client`, `data_pull`, `session`, or `*_cls`) to production modules.
   - All test-only inputs, mocks, fixtures, and temporary JSON configs belong strictly inside `*test.py` files (`pipeline_config_test.py`, `cftc_cot_monitor_test.py`, etc.), which build temporary test configs to call production modules and tools cleanly.
   - Create temporary test directories strictly under `test_tmp/` inside `d:\school\projects\repo` (gitignored and auto-cleaned via `tempfile.TemporaryDirectory(dir=...)`).

6. **Repo-contained file generation (`repo/` root only)**:
   - Generate all project files—including raw data (`inputs/data/`), derived outputs (`outputs/`), configs, logs, and temporary test directories (`test_tmp/`)—under `d:\school\projects\repo`, never in external OS user folders or system temp directories.

7. **Global system Python environment**:
   - Always use the global system Python 3.13.17 environment (`C:\Users\tyr06\AppData\Local\Programs\Python\Python313\python.exe`, configured in `.vscode/settings.json`); do not create or switch to separate virtual or conda environments.
