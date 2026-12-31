from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from module.cftc_cot_monitor import (
    CFTCCOTConfig,
    CFTCContractSpec,
    load_cftc_contract_mapping,
    parse_cftc_contracts,
)
from data_source_tool.cftc_data_pull import load_cftc_source_config
from data_source_tool.crawl4ai_news_threads_crawler import (
    VALID_SOURCE_KINDS,
    Crawl4AICrawlerConfig,
    Crawl4AISourceChannelConfig,
    Crawl4AISourceConfig,
)
from module.etf_flow_daily import ETFFlowDailyConfig
from module.etf_market_daily import ETFMarketDailyConfig
from module.finra_daily_short_sale_volume import FINRAShortVolumeConfig
from module.finra_monthly_margin_and_cash import FINRAMarginConfig
from module.fred_fed_banking_money_supply import FREDFedBankingConfig
from module.fred_household_investment import FREDHouseholdInvestmentConfig
from module.fred_household_liquidity_leverage import FREDHouseholdLiquidityConfig
from module.fred_index_daily import FREDIndexDailyConfig
from data_source_tool.holdings_data_source import (
    DEFAULT_USER_AGENT as DEFAULT_VWAP_USER_AGENT,
    IndexSpec,
    load_holdings_source_config,
    load_index_mapping,
    parse_index_specs,
)
from module.ici_fund_flows import ICIFundFlowsConfig
from module.index_vwap_calculator import DEFAULT_VWAP_OUTPUT_FILENAMES, VWAPConfig
from module.news_threads_analyzer import NewsThreadsAnalyzerConfig, SentimentModelConfig
from data_source_tool.occ_data_source import (
    DEFAULT_OCC_OPTION_MAPPING_PATH,
    DEFAULT_OCC_SOURCE_CONFIG_PATH,
    OCCOptionSpec,
    load_occ_option_mapping,
    parse_occ_option_mapping,
)
from module.occ_option_positioning import (
    DEFAULT_DAILY_OUTPUT_TEMPLATE as DEFAULT_OCC_DAILY_OUTPUT_TEMPLATE,
    DEFAULT_EXPIRATION_OUTPUT_TEMPLATE as DEFAULT_OCC_EXPIRATION_OUTPUT_TEMPLATE,
    OCCOptionPositioningConfig,
)
from module.pension_rebalancing import (
    DEFAULT_PENSION_MAPPING_PATH,
    PensionRebalancingConfig,
)
from data_source_tool.ppd_data_source import DEFAULT_PPD_SOURCE_CONFIG_PATH
from data_source_tool.sec_pension_data_source import DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH
from module.sentiment_attention_monitor import SentimentConfig
from module.tradition_rss_news_sentiment import TraditionRSSSentimentConfig
from data_source_tool.yfinance_data_source import (
    ETFSpec,
    load_etf_mapping,
    load_yfinance_source_config,
    parse_etf_mapping,
)


def parse_date_str(value: Optional[str], field_name: str) -> Optional[dt.date]:
    """Validate and parse an optional YYYY-MM-DD date string."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValueError(f"Config field '{field_name}' must be a YYYY-MM-DD string or null, got {type(value).__name__}.")
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"Config field '{field_name}' must be formatted as YYYY-MM-DD, got {value!r}.") from exc


def _validate_date_range(start_date: Optional[dt.date], end_date: Optional[dt.date], block_name: str) -> None:
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError(
            f"Block '{block_name}' has start_date ({start_date.isoformat()}) after end_date ({end_date.isoformat()})."
        )


@dataclass
class IndexTickersBlockConfig:
    """Nested index ticker configuration under fred_index_daily.index_tickers."""

    vol_tickers: List[str] = field(default_factory=list)
    rates_tickers: List[str] = field(default_factory=list)
    equity_tickers: List[str] = field(default_factory=list)
    credit_tickers: List[str] = field(default_factory=list)
    commodity_tickers: List[str] = field(default_factory=list)
    currency_tickers: List[str] = field(default_factory=list)


@dataclass
class ETFMarketDailyBlockConfig:
    """Parsed JSON configuration for the etf_market_daily block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    etf_market_previous_output_path: Optional[str] = None
    etf_market_output_path: str = "outputs/etf_market_daily_monitor.csv"
    etf_aggregates_previous_output_path: Optional[str] = None
    etf_aggregates_output_path: str = "outputs/etf_market_aggregates_and_spreads.csv"
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ret_window_days: int = 5
    rvol_window_days: int = 20
    rvol_min_periods: int = 10
    trading_days_per_year: int = 252
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    etf_mapping_path: Optional[str] = "data_source_tool/etf_mapping.json"
    etf_specs: Tuple[ETFSpec, ...] = ()


@dataclass
class ETFFlowDailyBlockConfig:
    """Parsed JSON configuration for the etf_flow_daily block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    etf_flow_cash_previous_output_path: Optional[str] = None
    etf_flow_cash_output_path: str = "outputs/etf_est_flow_cash.csv"
    etf_flow_non_cash_previous_output_path: Optional[str] = None
    etf_flow_non_cash_output_path: str = "outputs/etf_est_flow_non_cash.csv"
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ret_window_days: int = 5
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    holdings_config_path: Optional[str] = "data_source_tool/holdings_source_config.json"
    etf_mapping_path: Optional[str] = "data_source_tool/etf_mapping.json"
    etf_specs: Tuple[ETFSpec, ...] = ()
    rule_6c11_sources: Dict[str, str] = field(default_factory=dict)


@dataclass
class FREDIndexDailyBlockConfig:
    """Parsed JSON configuration for the fred_index_daily block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/fred_daily_liquidity_and_index.csv"
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ret_window_days: int = 5
    rvol_window_days: int = 20
    trading_days_per_year: int = 252
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"
    index_tickers: IndexTickersBlockConfig = field(default_factory=IndexTickersBlockConfig)


@dataclass
class FREDFedBankingBlockConfig:
    """Parsed JSON configuration for the fred_fed_banking_money_supply block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/fred_fed_banking_money_supply.csv"
    warmup_days: int = 400
    fred_slow_diff_periods: int = 4
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


@dataclass
class FREDHouseholdLiquidityBlockConfig:
    """Parsed JSON configuration for the fred_household_liquidity_leverage block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/fred_household_liquidity_leverage.csv"
    warmup_days: int = 400
    z_window_slow: int = 12
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    fred_slow_diff_periods: int = 4
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


@dataclass
class FREDHouseholdInvestmentBlockConfig:
    """Parsed JSON configuration for the fred_household_investment block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/fred_household_investment.csv"
    warmup_days: int = 400
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


@dataclass
class FINRAMarginBlockConfig:
    """Parsed JSON configuration for the finra_monthly_margin_and_cash block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/finra_monthly_margin_and_cash.csv"
    finra_config_path: Optional[str] = "data_source_tool/finra_source_config.json"


@dataclass
class FINRAShortVolumeBlockConfig:
    """Parsed JSON configuration for the finra_daily_short_sale_volume block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/finra_daily_short_sale_volume.csv"
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    finra_config_path: Optional[str] = "data_source_tool/finra_source_config.json"
    etf_mapping_path: Optional[str] = "data_source_tool/etf_mapping.json"
    etf_specs: Tuple[ETFSpec, ...] = ()


@dataclass
class ICIFundFlowsBlockConfig:
    """Parsed JSON configuration for the ici_fund_flows block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/ici_fund_flows.csv"
    warmup_days: int = 400
    z_window_slow: int = 12
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ici_ma_window: int = 4
    ici_ma_min_periods: int = 2
    ici_config_path: Optional[str] = "data_source_tool/ici_source_config.json"


@dataclass
class TraditionRSSSentimentBlockConfig:
    """Parsed JSON configuration for the tradition_rss_news_sentiment block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = "outputs/tradition_rss_news_sentiment.csv"
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)


VALID_INTERVALS = {
    "1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h",
    "1d", "5d", "1wk", "1mo", "3mo",
}


@dataclass
class IndexVWAPBlockConfig:
    """Parsed JSON configuration for the index_vwap_calculator block."""

    enabled: bool = True
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    previous_output_paths: Dict[str, Dict[str, str]] = field(default_factory=dict)
    output_dir: str = "outputs"
    output_filenames: Dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_VWAP_OUTPUT_FILENAMES)
    )
    index_mapping_path: Optional[str] = "data_source_tool/index_mapping.json"
    index_specs: Tuple[IndexSpec, ...] = ()
    holdings_config_path: Optional[str] = "data_source_tool/holdings_source_config.json"
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    holdings_urls: Dict[str, str] = field(default_factory=dict)
    intervals: Tuple[str, ...] = ("1d", "5m")
    period_daily: str = "60d"
    period_intraday: str = "60d"
    top_n: int = 30
    auto_adjust: bool = False
    normalize_components_weight: bool = False
    include_proxy: bool = True
    market_tz: str = "America/New_York"
    download_batch_size: int = 60
    request_timeout: int = 20
    user_agent: str = DEFAULT_VWAP_USER_AGENT


VALID_CFTC_REPORT_TYPES = {"TFF", "Disaggregated"}


@dataclass
class CFTCCOTBlockConfig:
    """Parsed JSON configuration for the cftc_cot_monitor block."""

    enabled: bool = True
    start_date: str = "2005-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_dir: str = "outputs"
    long_output_path: str = "outputs/cftc_cot_positioning_long.csv"
    wide_output_path: str = "outputs/cftc_cot_positioning_wide.csv"
    cftc_source_config_path: Optional[str] = "data_source_tool/cftc_source_config.json"
    tff_dataset_id: str = "gpe5-46if"
    disaggregated_dataset_id: str = "72hh-3qpy"
    base_url: str = "https://publicreporting.cftc.gov/resource"
    report_types: Tuple[str, ...] = ("TFF", "Disaggregated")
    include_optional_contracts: bool = True
    tff_codes: Optional[Tuple[str, ...]] = None
    disaggregated_codes: Optional[Tuple[str, ...]] = None
    contract_mapping_path: Optional[str] = "data_source_tool/cftc_contract_mapping.json"
    contracts: Tuple[CFTCContractSpec, ...] = ()
    cot_sentiment_index_rolling_weeks: int = 156
    cot_min_periods: int = 52
    zscore_ddof: int = 0
    page_size: int = 50000
    request_timeout: int = 30
    max_retries: int = 3
    user_agent: str = "Mozilla/5.0 (compatible; CFTCCOTMonitor/1.0)"


@dataclass
class NewsThreadsCrawlerBlockConfig:
    """Parsed JSON configuration for the news_threads_crawler block."""

    enabled: bool = True
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    previous_output_json_path: Optional[str] = None
    output_json_path: Optional[str] = None
    previous_output_csv_path: Optional[str] = None
    output_csv_path: Optional[str] = None
    sources_metadata_path: Optional[str] = None
    default_kind: str = "news"
    crawl_url_sources: bool = True
    keyword_search_enabled: bool = True
    urls: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    search_url_templates: List[str] = field(default_factory=list)
    sources: List[Crawl4AISourceConfig] = field(default_factory=list)
    search_engines: List[Crawl4AISourceConfig] = field(default_factory=list)
    search_engine_overrides: Optional[Dict[str, bool]] = None
    include_live_content: bool = True
    include_snippets: bool = True
    snippet_max_chars: int = 280
    keep_undated_items: bool = True
    filter_by_keywords: bool = False
    headless: bool = True
    enable_stealth: bool = True
    user_agent: Optional[str] = None
    storage_state_path: Optional[str] = None
    use_persistent_context: bool = False
    user_data_dir: Optional[str] = None
    page_timeout_ms: int = 30000
    delay_before_return_html: float = 2.0
    wait_until: str = "domcontentloaded"
    word_count_threshold: int = 10
    bypass_cache: bool = True
    max_concurrent: int = 5
    archive_dir: Optional[str] = None
    archive_filename_template: Optional[str] = None
    use_existing_crawled_data: bool = False
    reuse_existing_only: bool = False
    existing_crawled_dir: Optional[str] = None
    history_parquet_path: Optional[str] = None


@dataclass
class NewsThreadsAnalyzerBlockConfig:
    """Parsed JSON configuration for the news_threads_analyzer module block."""

    enabled: bool = True
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    nssi_output_path: Optional[str] = None
    per_source_previous_output_path: Optional[str] = None
    per_source_nssi_output_path: Optional[str] = None
    sentiment_labels_path: Optional[str] = None
    log_path: Optional[str] = None
    models: Dict[str, SentimentModelConfig] = field(default_factory=dict)
    crawler: NewsThreadsCrawlerBlockConfig = field(
        default_factory=NewsThreadsCrawlerBlockConfig
    )


@dataclass
class OCCOptionPositioningBlockConfig:
    """Parsed JSON configuration for the occ_option_positioning block."""

    enabled: bool = True
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    occ_source_config_path: Optional[str] = DEFAULT_OCC_SOURCE_CONFIG_PATH
    option_mapping_path: Optional[str] = DEFAULT_OCC_OPTION_MAPPING_PATH
    option_specs: Tuple[OCCOptionSpec, ...] = ()
    asset_types: Optional[Tuple[str, ...]] = None
    output_dir: str = "outputs"
    daily_filename_template: str = DEFAULT_OCC_DAILY_OUTPUT_TEMPLATE
    expiration_filename_template: str = DEFAULT_OCC_EXPIRATION_OUTPUT_TEMPLATE
    previous_output_paths: Dict[str, Dict[str, str]] = field(default_factory=dict)


@dataclass
class PensionRebalancingBlockConfig:
    """Parsed JSON configuration for the pension_rebalancing block."""

    enabled: bool = True
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_paths: Dict[str, str] = field(default_factory=dict)
    output_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "quarterly_holdings": "outputs/pension_z1_holdings_quarterly.csv",
            "rebalancing_pressure": "outputs/pension_rebalancing_pressure.csv",
        }
    )
    warmup_days: int = 400
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"
    ppd_config_path: Optional[str] = DEFAULT_PPD_SOURCE_CONFIG_PATH
    sec_pension_config_path: Optional[str] = DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    mapping_path: Optional[str] = DEFAULT_PENSION_MAPPING_PATH
    benchmark_proxies: Optional[Dict[str, Optional[str]]] = None
    target_weights_override: Optional[Dict[str, Optional[Dict[str, float]]]] = None
    rebalance_participation: Optional[Dict[str, float]] = None
    drift_band_bps: Optional[float] = None
    use_ppd_targets: Optional[bool] = None
    use_sec_targets: Optional[bool] = None
    z_window_daily: Optional[int] = None
    z_clip: Optional[float] = None
    z_min_periods_divisor: Optional[int] = None
    z_min_periods_floor: Optional[int] = None
    month_end_window_days: Optional[int] = None
    quarter_end_window_days: Optional[int] = None


@dataclass
class PipelineConfig:
    """Top-level parsed pipeline configuration across all project blocks."""

    config_path: str
    blocks_to_run: List[str] = field(
        default_factory=lambda: [
            "etf_market_daily",
            "etf_flow_daily",
            "fred_index_daily",
            "fred_fed_banking_money_supply",
            "fred_household_liquidity_leverage",
            "fred_household_investment",
            "finra_monthly_margin_and_cash",
            "finra_daily_short_sale_volume",
            "ici_fund_flows",
            "tradition_rss_news_sentiment",
            "index_vwap_calculator",
            "cftc_cot_monitor",
        ]
    )
    etf_market_daily: ETFMarketDailyBlockConfig = field(
        default_factory=ETFMarketDailyBlockConfig
    )
    etf_flow_daily: ETFFlowDailyBlockConfig = field(
        default_factory=ETFFlowDailyBlockConfig
    )
    fred_index_daily: FREDIndexDailyBlockConfig = field(
        default_factory=FREDIndexDailyBlockConfig
    )
    fred_fed_banking_money_supply: FREDFedBankingBlockConfig = field(
        default_factory=FREDFedBankingBlockConfig
    )
    fred_household_liquidity_leverage: FREDHouseholdLiquidityBlockConfig = field(
        default_factory=FREDHouseholdLiquidityBlockConfig
    )
    fred_household_investment: FREDHouseholdInvestmentBlockConfig = field(
        default_factory=FREDHouseholdInvestmentBlockConfig
    )
    finra_monthly_margin_and_cash: FINRAMarginBlockConfig = field(
        default_factory=FINRAMarginBlockConfig
    )
    finra_daily_short_sale_volume: FINRAShortVolumeBlockConfig = field(
        default_factory=FINRAShortVolumeBlockConfig
    )
    ici_fund_flows: ICIFundFlowsBlockConfig = field(
        default_factory=ICIFundFlowsBlockConfig
    )
    tradition_rss_news_sentiment: TraditionRSSSentimentBlockConfig = field(
        default_factory=TraditionRSSSentimentBlockConfig
    )
    index_vwap_calculator: IndexVWAPBlockConfig = field(
        default_factory=IndexVWAPBlockConfig
    )
    cftc_cot_monitor: CFTCCOTBlockConfig = field(
        default_factory=CFTCCOTBlockConfig
    )
    news_threads_crawler: NewsThreadsCrawlerBlockConfig = field(
        default_factory=NewsThreadsCrawlerBlockConfig
    )
    news_threads_analyzer: NewsThreadsAnalyzerBlockConfig = field(
        default_factory=NewsThreadsAnalyzerBlockConfig
    )
    occ_option_positioning: OCCOptionPositioningBlockConfig = field(
        default_factory=OCCOptionPositioningBlockConfig
    )
    pension_rebalancing: PensionRebalancingBlockConfig = field(
        default_factory=PensionRebalancingBlockConfig
    )


def load_json_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Read and parse a JSON configuration file from disk."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON config must be an object, got {type(data).__name__}.")
    return data


def _coerce_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_sentiment_subblock(
    raw_sentiment: Any,
    fallback_rss_feeds: Any = None,
    fallback_user_agent: Optional[str] = None,
    block_name: str = "tradition_rss_news_sentiment",
) -> SentimentConfig:
    """Parse and validate the 'sentiment' sub-block nested inside tradition_rss_news_sentiment."""
    if raw_sentiment is None:
        raw_s: Dict[str, Any] = {}
    elif isinstance(raw_sentiment, dict):
        raw_s = raw_sentiment
    else:
        raise ValueError(f"'{block_name}.sentiment' must be a JSON object.")

    defaults = SentimentConfig()
    keywords_raw = raw_s.get("keywords", defaults.keywords)
    pos_raw = raw_s.get("positive_words", defaults.positive_words)
    neg_raw = raw_s.get("negative_words", defaults.negative_words)
    rss_raw = raw_s.get("rss_feeds", fallback_rss_feeds if fallback_rss_feeds is not None else defaults.rss_feeds)

    if not isinstance(keywords_raw, list):
        raise ValueError(f"'{block_name}.sentiment.keywords' must be a list of strings.")
    if not isinstance(pos_raw, list):
        raise ValueError(f"'{block_name}.sentiment.positive_words' must be a list of strings.")
    if not isinstance(neg_raw, list):
        raise ValueError(f"'{block_name}.sentiment.negative_words' must be a list of strings.")
    if not isinstance(rss_raw, dict):
        raise ValueError(f"'{block_name}.sentiment.rss_feeds' must be a JSON object.")

    request_timeout = int(raw_s.get("request_timeout", defaults.request_timeout))
    z_window = int(raw_s.get("z_window", defaults.z_window))
    z_min_periods = int(raw_s.get("z_min_periods", defaults.z_min_periods))
    z_clip = float(raw_s.get("z_clip", defaults.z_clip))
    if request_timeout < 1:
        raise ValueError(f"'{block_name}.sentiment.request_timeout' must be >= 1.")
    if z_window < 1 or z_min_periods < 1:
        raise ValueError(f"'{block_name}.sentiment.z_window' and 'z_min_periods' must be >= 1.")

    return SentimentConfig(
        keywords=[str(k) for k in keywords_raw],
        timeframe=str(raw_s.get("timeframe", defaults.timeframe)),
        geo=str(raw_s.get("geo", defaults.geo)),
        enable_google_trends=bool(raw_s.get("enable_google_trends", defaults.enable_google_trends)),
        trends_sleep_sec=float(raw_s.get("trends_sleep_sec", defaults.trends_sleep_sec)),
        rss_feeds={str(k): str(v) for k, v in rss_raw.items()},
        positive_words=[str(w) for w in pos_raw],
        negative_words=[str(w) for w in neg_raw],
        request_timeout=request_timeout,
        user_agent=_coerce_optional_str(raw_s.get("user_agent")) or fallback_user_agent or defaults.user_agent,
        z_window=z_window,
        z_min_periods=z_min_periods,
        z_clip=z_clip,
    )


def _parse_str_ticker_list(value: Any, field_name: str) -> List[str]:
    if not isinstance(value, list):
        raise ValueError(f"'{field_name}' must be a list of ticker strings.")
    return [str(t).strip() for t in value if str(t).strip()]


def _parse_index_tickers_subblock(
    raw_idx_block: Any,
    raw_parent: Dict[str, Any],
    defaults: FREDIndexDailyConfig,
    block_name: str = "fred_index_daily",
) -> IndexTickersBlockConfig:
    if raw_idx_block is None:
        raw_idx: Dict[str, Any] = {}
    elif isinstance(raw_idx_block, dict):
        raw_idx = raw_idx_block
    else:
        raise ValueError(f"'{block_name}.index_tickers' must be a JSON object grouping index ticker lists.")

    def _pick(key: str, default_val: Any) -> Any:
        return raw_idx[key] if key in raw_idx else raw_parent.get(key, default_val)

    return IndexTickersBlockConfig(
        vol_tickers=_parse_str_ticker_list(
            _pick("vol_tickers", list(defaults.vol_tickers)),
            f"{block_name}.index_tickers.vol_tickers",
        ),
        rates_tickers=_parse_str_ticker_list(
            _pick("rates_tickers", list(defaults.rates_tickers)),
            f"{block_name}.index_tickers.rates_tickers",
        ),
        equity_tickers=_parse_str_ticker_list(
            _pick("equity_tickers", list(defaults.equity_tickers)),
            f"{block_name}.index_tickers.equity_tickers",
        ),
        credit_tickers=_parse_str_ticker_list(
            _pick("credit_tickers", list(defaults.credit_tickers)),
            f"{block_name}.index_tickers.credit_tickers",
        ),
        commodity_tickers=_parse_str_ticker_list(
            _pick("commodity_tickers", list(defaults.commodity_tickers)),
            f"{block_name}.index_tickers.commodity_tickers",
        ),
        currency_tickers=_parse_str_ticker_list(
            _pick("currency_tickers", list(defaults.currency_tickers)),
            f"{block_name}.index_tickers.currency_tickers",
        ),
    )


def _resolve_tool_cfg_path(
    raw: Dict[str, Any],
    key: str,
    default_filename: str,
    config_dir: Optional[Path] = None,
) -> Optional[str]:
    if key in raw:
        val = _coerce_optional_str(raw.get(key))
        if val is not None and not Path(val).is_absolute():
            if config_dir is not None and (config_dir / val).is_file():
                return str(config_dir / val)
            if not Path(val).is_file() and (Path("data_source_tool") / val).is_file():
                return (Path("data_source_tool") / val).as_posix()
        return val
    candidates = [config_dir / default_filename] if config_dir is not None else []
    candidates.append(Path(default_filename))
    found = next((c for c in candidates if c.is_file()), None)
    return found.as_posix() if found is not None else None


def _require_dict_and_dates(
    raw_block: Optional[Dict[str, Any]],
    block_name: str,
    default_start: str,
) -> Tuple[Dict[str, Any], bool, str, Optional[str]]:
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError(f"'{block_name}' config block must be a JSON object.")
    start_str = _coerce_optional_str(raw.get("start_date")) or default_start
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, f"{block_name}.start_date")
    end_dt = parse_date_str(end_str, f"{block_name}.end_date")
    _validate_date_range(start_dt, end_dt, block_name)
    return raw, bool(raw.get("enabled", True)), start_str, end_str


def _resolve_single_io_paths(raw: Dict[str, Any], default_out: str) -> Tuple[Optional[str], str]:
    prev_path = _coerce_optional_str(raw.get("previous_output_path"))
    out_path = _coerce_optional_str(raw.get("output_path")) or prev_path or default_out
    return prev_path, out_path


def _resolve_etf_mapping(
    raw: Dict[str, Any], config_dir: Optional[Path]
) -> Tuple[Optional[str], Tuple[ETFSpec, ...]]:
    raw_etf_mapping = raw.get("etf_mapping")
    if "etf_mapping_path" in raw:
        etf_mapping_path = _coerce_optional_str(raw.get("etf_mapping_path"))
    elif raw_etf_mapping is not None:
        etf_mapping_path = None
    else:
        etf_mapping_path = _resolve_tool_cfg_path(
            raw, "etf_mapping_path", "data_source_tool/etf_mapping.json", config_dir
        )

    if raw_etf_mapping is not None:
        etf_specs = parse_etf_mapping(raw_etf_mapping)
    elif etf_mapping_path is not None:
        etf_specs = load_etf_mapping(etf_mapping_path, config_dir=config_dir)
    else:
        etf_specs = ()
    return etf_mapping_path, etf_specs


def parse_etf_market_daily_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> ETFMarketDailyBlockConfig:
    defaults = ETFMarketDailyConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(raw_block, "etf_market_daily", defaults.start_date)
    mkt_prev = _coerce_optional_str(raw.get("etf_market_previous_output_path"))
    mkt_out = _coerce_optional_str(raw.get("etf_market_output_path")) or mkt_prev or defaults.etf_market_output_path
    agg_prev = _coerce_optional_str(raw.get("etf_aggregates_previous_output_path"))
    agg_out = (
        _coerce_optional_str(raw.get("etf_aggregates_output_path"))
        or agg_prev
        or defaults.etf_aggregates_output_path
    )
    yf_cfg_path = _resolve_tool_cfg_path(
        raw, "yfinance_config_path", "data_source_tool/yfinance_source_config.json", config_dir
    )
    etf_mapping_path, etf_specs = _resolve_etf_mapping(raw, config_dir)
    return ETFMarketDailyBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        etf_market_previous_output_path=mkt_prev,
        etf_market_output_path=mkt_out,
        etf_aggregates_previous_output_path=agg_prev,
        etf_aggregates_output_path=agg_out,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_daily=int(raw.get("z_window_daily", defaults.z_window_daily)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        ret_window_days=int(raw.get("ret_window_days", defaults.ret_window_days)),
        rvol_window_days=int(raw.get("rvol_window_days", defaults.rvol_window_days)),
        rvol_min_periods=int(raw.get("rvol_min_periods", defaults.rvol_min_periods)),
        trading_days_per_year=int(raw.get("trading_days_per_year", defaults.trading_days_per_year)),
        yfinance_config_path=yf_cfg_path,
        etf_mapping_path=etf_mapping_path,
        etf_specs=etf_specs,
    )


def parse_etf_flow_daily_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> ETFFlowDailyBlockConfig:
    defaults = ETFFlowDailyConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(raw_block, "etf_flow_daily", defaults.start_date)
    cash_prev = _coerce_optional_str(raw.get("etf_flow_cash_previous_output_path"))
    cash_out = _coerce_optional_str(raw.get("etf_flow_cash_output_path")) or cash_prev or defaults.etf_flow_cash_output_path
    non_cash_prev = _coerce_optional_str(raw.get("etf_flow_non_cash_previous_output_path"))
    non_cash_out = (
        _coerce_optional_str(raw.get("etf_flow_non_cash_output_path"))
        or non_cash_prev
        or defaults.etf_flow_non_cash_output_path
    )
    yf_cfg_path = _resolve_tool_cfg_path(
        raw, "yfinance_config_path", "data_source_tool/yfinance_source_config.json", config_dir
    )
    holdings_cfg_path = _resolve_tool_cfg_path(
        raw, "holdings_config_path", "data_source_tool/holdings_source_config.json", config_dir
    )
    etf_mapping_path, etf_specs = _resolve_etf_mapping(raw, config_dir)
    raw_6c11 = raw.get("rule_6c11_sources")
    if raw_6c11 is not None and not isinstance(raw_6c11, dict):
        raise ValueError("'etf_flow_daily.rule_6c11_sources' must be a JSON object.")
    rule_6c11_sources = {
        str(k).strip().upper(): str(v).strip()
        for k, v in (raw_6c11 or {}).items()
        if str(k).strip() and v is not None and str(v).strip()
    }
    return ETFFlowDailyBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        etf_flow_cash_previous_output_path=cash_prev,
        etf_flow_cash_output_path=cash_out,
        etf_flow_non_cash_previous_output_path=non_cash_prev,
        etf_flow_non_cash_output_path=non_cash_out,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_daily=int(raw.get("z_window_daily", defaults.z_window_daily)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        ret_window_days=int(raw.get("ret_window_days", defaults.ret_window_days)),
        yfinance_config_path=yf_cfg_path,
        holdings_config_path=holdings_cfg_path,
        etf_mapping_path=etf_mapping_path,
        etf_specs=etf_specs,
        rule_6c11_sources=rule_6c11_sources,
    )


def parse_fred_index_daily_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FREDIndexDailyBlockConfig:
    defaults = FREDIndexDailyConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(raw_block, "fred_index_daily", defaults.start_date)
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    fed_cfg_path = _resolve_tool_cfg_path(
        raw, "fed_config_path", "data_source_tool/fed_source_config.json", config_dir
    )
    idx_cfg = _parse_index_tickers_subblock(raw.get("index_tickers"), raw, defaults, "fred_index_daily")
    return FREDIndexDailyBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_daily=int(raw.get("z_window_daily", defaults.z_window_daily)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        ret_window_days=int(raw.get("ret_window_days", defaults.ret_window_days)),
        rvol_window_days=int(raw.get("rvol_window_days", defaults.rvol_window_days)),
        trading_days_per_year=int(raw.get("trading_days_per_year", defaults.trading_days_per_year)),
        fed_config_path=fed_cfg_path,
        index_tickers=idx_cfg,
    )


def parse_fred_fed_banking_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FREDFedBankingBlockConfig:
    defaults = FREDFedBankingConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "fred_fed_banking_money_supply", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    fed_cfg_path = _resolve_tool_cfg_path(
        raw, "fed_config_path", "data_source_tool/fed_source_config.json", config_dir
    )
    return FREDFedBankingBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        fred_slow_diff_periods=int(raw.get("fred_slow_diff_periods", defaults.fred_slow_diff_periods)),
        fed_config_path=fed_cfg_path,
    )


def parse_fred_household_liquidity_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FREDHouseholdLiquidityBlockConfig:
    defaults = FREDHouseholdLiquidityConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "fred_household_liquidity_leverage", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    fed_cfg_path = _resolve_tool_cfg_path(
        raw, "fed_config_path", "data_source_tool/fed_source_config.json", config_dir
    )
    return FREDHouseholdLiquidityBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_slow=int(raw.get("z_window_slow", defaults.z_window_slow)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        fred_slow_diff_periods=int(raw.get("fred_slow_diff_periods", defaults.fred_slow_diff_periods)),
        fed_config_path=fed_cfg_path,
    )


def parse_fred_household_investment_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FREDHouseholdInvestmentBlockConfig:
    defaults = FREDHouseholdInvestmentConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "fred_household_investment", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    fed_cfg_path = _resolve_tool_cfg_path(
        raw, "fed_config_path", "data_source_tool/fed_source_config.json", config_dir
    )
    return FREDHouseholdInvestmentBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        fed_config_path=fed_cfg_path,
    )


def parse_finra_margin_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FINRAMarginBlockConfig:
    defaults = FINRAMarginConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "finra_monthly_margin_and_cash", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    finra_cfg_path = _resolve_tool_cfg_path(
        raw, "finra_config_path", "data_source_tool/finra_source_config.json", config_dir
    )
    return FINRAMarginBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        finra_config_path=finra_cfg_path,
    )


def parse_finra_short_volume_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> FINRAShortVolumeBlockConfig:
    defaults = FINRAShortVolumeConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "finra_daily_short_sale_volume", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    finra_cfg_path = _resolve_tool_cfg_path(
        raw, "finra_config_path", "data_source_tool/finra_source_config.json", config_dir
    )
    etf_mapping_path, etf_specs = _resolve_etf_mapping(raw, config_dir)
    return FINRAShortVolumeBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_daily=int(raw.get("z_window_daily", defaults.z_window_daily)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        finra_config_path=finra_cfg_path,
        etf_mapping_path=etf_mapping_path,
        etf_specs=etf_specs,
    )


def parse_ici_fund_flows_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> ICIFundFlowsBlockConfig:
    defaults = ICIFundFlowsConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(raw_block, "ici_fund_flows", defaults.start_date)
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    ici_cfg_path = _resolve_tool_cfg_path(
        raw, "ici_config_path", "data_source_tool/ici_source_config.json", config_dir
    )
    return ICIFundFlowsBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        warmup_days=int(raw.get("warmup_days", defaults.warmup_days)),
        z_window_slow=int(raw.get("z_window_slow", defaults.z_window_slow)),
        z_clip=float(raw.get("z_clip", defaults.z_clip)),
        z_min_periods_divisor=int(raw.get("z_min_periods_divisor", defaults.z_min_periods_divisor)),
        z_min_periods_floor=int(raw.get("z_min_periods_floor", defaults.z_min_periods_floor)),
        ici_ma_window=int(raw.get("ici_ma_window", defaults.ici_ma_window)),
        ici_ma_min_periods=int(raw.get("ici_ma_min_periods", defaults.ici_ma_min_periods)),
        ici_config_path=ici_cfg_path,
    )


def parse_tradition_rss_sentiment_config(
    raw_block: Optional[Dict[str, Any]],
) -> TraditionRSSSentimentBlockConfig:
    defaults = TraditionRSSSentimentConfig()
    raw, enabled, start_str, end_str = _require_dict_and_dates(
        raw_block, "tradition_rss_news_sentiment", defaults.start_date
    )
    prev_path, out_path = _resolve_single_io_paths(raw, defaults.output_path)
    sentiment_cfg = _parse_sentiment_subblock(
        raw.get("sentiment"),
        fallback_rss_feeds=raw.get("rss_feeds"),
        fallback_user_agent=_coerce_optional_str(raw.get("user_agent")),
        block_name="tradition_rss_news_sentiment",
    )
    return TraditionRSSSentimentBlockConfig(
        enabled=enabled,
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_path=out_path,
        sentiment=sentiment_cfg,
    )


def _normalize_intervals(raw_block: Dict[str, Any]) -> Tuple[str, ...]:
    raw_val = raw_block.get("intervals", raw_block.get("interval", ["1d", "5m"]))
    if isinstance(raw_val, str):
        token = raw_val.strip()
        items = ["1d", "5m"] if token == "both" else [token]
    elif isinstance(raw_val, list):
        items = [str(item).strip() for item in raw_val if str(item).strip()]
    else:
        raise ValueError(
            "'index_vwap_calculator.intervals' must be a list of interval strings (e.g. ['1d', '5m'])."
        )

    if not items:
        raise ValueError("'index_vwap_calculator.intervals' cannot be empty.")

    deduped: List[str] = []
    for item in items:
        if item not in VALID_INTERVALS:
            raise ValueError(
                f"Unsupported interval {item!r} in 'index_vwap_calculator'. "
                f"Valid intervals: {sorted(VALID_INTERVALS)}"
            )
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _normalize_previous_paths(raw_prev: Any) -> Dict[str, Dict[str, str]]:
    """
    Normalize previous_output_paths into {interval: {etf|stocks|proxy: path}}.

    Supports both nested per-interval mappings:
      {"1d": {"etf": "...", "stocks": "...", "proxy": "..."}, "5m": {...}}
    and flat keys:
      {"etf_1d": "...", "stocks_1d": "...", "proxy_1d": "..."}
    """
    if raw_prev is None:
        return {}
    if not isinstance(raw_prev, dict):
        raise ValueError(
            "'index_vwap_calculator.previous_output_paths' must be an object mapping intervals (or keys) to file paths."
        )

    out: Dict[str, Dict[str, str]] = {}
    for key, val in raw_prev.items():
        if val is None:
            continue
        if isinstance(val, dict):
            interval_key = str(key).strip()
            out.setdefault(interval_key, {}).update(
                {
                    str(sub_k).strip(): str(sub_v).strip()
                    for sub_k, sub_v in val.items()
                    if sub_v is not None and str(sub_v).strip()
                }
            )
        elif isinstance(val, str) and val.strip():
            flat_key = str(key).strip()
            if "_" in flat_key:
                kind, interval_key = flat_key.split("_", 1)
                out.setdefault(interval_key, {})[kind] = val.strip()
            else:
                out.setdefault("default", {})[flat_key] = val.strip()
        else:
            raise ValueError(
                f"Invalid entry in 'previous_output_paths[{key!r}]': expected dict or path string."
            )
    return out


def parse_index_vwap_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> IndexVWAPBlockConfig:
    """Parse and validate the index_vwap_calculator JSON config block."""
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError("'index_vwap_calculator' config block must be a JSON object.")

    start_str = _coerce_optional_str(raw.get("start_date"))
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, "index_vwap_calculator.start_date")
    end_dt = parse_date_str(end_str, "index_vwap_calculator.end_date")
    _validate_date_range(start_dt, end_dt, "index_vwap_calculator")

    intervals = _normalize_intervals(raw)

    prev_raw = raw.get("previous_output_paths", raw.get("previous_output_path"))
    prev_paths = _normalize_previous_paths(prev_raw)

    holdings_cfg_path = _resolve_tool_cfg_path(
        raw, "holdings_config_path", "data_source_tool/holdings_source_config.json", config_dir
    )
    yf_cfg_path = _resolve_tool_cfg_path(
        raw, "yfinance_config_path", "data_source_tool/yfinance_source_config.json", config_dir
    )
    holdings_tool_cfg = load_holdings_source_config(holdings_cfg_path) if holdings_cfg_path else load_holdings_source_config(None)
    yf_tool_cfg = load_yfinance_source_config(yf_cfg_path) if yf_cfg_path else load_yfinance_source_config(None)

    raw_urls = raw.get("holdings_urls")
    if raw_urls is not None and not isinstance(raw_urls, dict):
        raise ValueError("'index_vwap_calculator.holdings_urls' must be a JSON object.")
    holdings_urls = {**holdings_tool_cfg.holdings_urls, **{str(k): str(v) for k, v in (raw_urls or {}).items() if v}}

    raw_filenames = raw.get("output_filenames")
    if raw_filenames is not None and not isinstance(raw_filenames, dict):
        raise ValueError("'index_vwap_calculator.output_filenames' must be a JSON object.")
    output_filenames = {
        **DEFAULT_VWAP_OUTPUT_FILENAMES,
        **{str(k): str(v) for k, v in (raw_filenames or {}).items() if v},
    }

    raw_specs = raw.get("index_specs")
    if "index_mapping_path" in raw:
        index_mapping_path = _coerce_optional_str(raw.get("index_mapping_path"))
    elif raw_specs is not None:
        index_mapping_path = None
    else:
        default_mapping = (
            Path(config_dir / "data_source_tool/index_mapping.json")
            if config_dir
            else Path("data_source_tool/index_mapping.json")
        )
        index_mapping_path = (
            "data_source_tool/index_mapping.json"
            if (default_mapping.is_file() or Path("data_source_tool/index_mapping.json").is_file())
            else None
        )

    if raw_specs is not None:
        index_specs = parse_index_specs(raw_specs)
    elif index_mapping_path is not None:
        index_specs = load_index_mapping(index_mapping_path, config_dir=config_dir)
    else:
        index_specs = ()

    norm_weights = bool(raw.get("normalize_components_weight", False))

    return IndexVWAPBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        previous_output_paths=prev_paths,
        output_dir=_coerce_optional_str(raw.get("output_dir")) or "outputs",
        output_filenames=output_filenames,
        index_mapping_path=index_mapping_path,
        index_specs=index_specs,
        holdings_config_path=holdings_cfg_path,
        yfinance_config_path=yf_cfg_path,
        holdings_urls=holdings_urls,
        intervals=intervals,
        period_daily=str(raw.get("period_daily", yf_tool_cfg.period_daily)),
        period_intraday=str(raw.get("period_intraday", yf_tool_cfg.period_intraday)),
        top_n=int(raw.get("top_n", 30)),
        auto_adjust=bool(raw.get("auto_adjust", False)),
        normalize_components_weight=norm_weights,
        include_proxy=bool(raw.get("include_proxy", True)),
        market_tz=_coerce_optional_str(raw.get("market_tz")) or yf_tool_cfg.market_tz,
        download_batch_size=int(raw.get("download_batch_size", yf_tool_cfg.download_batch_size)),
        request_timeout=int(raw.get("request_timeout", yf_tool_cfg.request_timeout)),
        user_agent=_coerce_optional_str(raw.get("user_agent")) or yf_tool_cfg.user_agent,
    )


def _normalize_cftc_report_types(raw_val: Any) -> Tuple[str, ...]:
    if raw_val is None:
        return ("TFF", "Disaggregated")
    if isinstance(raw_val, str):
        items = [raw_val.strip()]
    elif isinstance(raw_val, list):
        items = [str(item).strip() for item in raw_val if str(item).strip()]
    else:
        raise ValueError("'cftc_cot_monitor.report_types' must be a list of 'TFF' and/or 'Disaggregated'.")

    if not items:
        raise ValueError("'cftc_cot_monitor.report_types' cannot be empty.")

    deduped: List[str] = []
    for item in items:
        if item not in VALID_CFTC_REPORT_TYPES:
            raise ValueError(
                f"Unsupported report_type {item!r} in 'cftc_cot_monitor'. "
                f"Valid values: {sorted(VALID_CFTC_REPORT_TYPES)}"
            )
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _normalize_optional_code_list(raw_val: Any, field_name: str) -> Optional[Tuple[str, ...]]:
    if raw_val is None:
        return None
    if not isinstance(raw_val, list):
        raise ValueError(f"'{field_name}' must be a list of CFTC contract codes or null.")
    return tuple(str(c).strip().upper() for c in raw_val if str(c).strip())


def parse_cftc_cot_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> CFTCCOTBlockConfig:
    """Parse and validate the cftc_cot_monitor JSON config block."""
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError("'cftc_cot_monitor' config block must be a JSON object.")

    start_str = _coerce_optional_str(raw.get("start_date")) or "2005-01-01"
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, "cftc_cot_monitor.start_date")
    end_dt = parse_date_str(end_str, "cftc_cot_monitor.end_date")
    _validate_date_range(start_dt, end_dt, "cftc_cot_monitor")

    output_dir = _coerce_optional_str(raw.get("output_dir")) or "outputs"
    prev_path = _coerce_optional_str(raw.get("previous_output_path"))
    long_out = (
        _coerce_optional_str(raw.get("long_output_path"))
        or prev_path
        or Path(output_dir, "cftc_cot_positioning_long.csv").as_posix()
    )
    wide_out = (
        _coerce_optional_str(raw.get("wide_output_path"))
        or Path(output_dir, "cftc_cot_positioning_wide.csv").as_posix()
    )

    cftc_src_cfg_path = _resolve_tool_cfg_path(
        raw, "cftc_source_config_path", "data_source_tool/cftc_source_config.json", config_dir
    )
    cftc_tool_cfg = (
        load_cftc_source_config(cftc_src_cfg_path)
        if cftc_src_cfg_path
        else load_cftc_source_config(None)
    )

    cot_sentiment_index_rolling_weeks = int(
        raw.get("cot_sentiment_index_rolling_weeks", 156)
    )
    cot_min_periods = int(raw.get("cot_min_periods", 52))
    zscore_ddof = int(raw.get("zscore_ddof", 0))
    page_size = int(raw.get("page_size", cftc_tool_cfg.page_size))
    request_timeout = int(raw.get("request_timeout", cftc_tool_cfg.request_timeout))
    max_retries = int(raw.get("max_retries", cftc_tool_cfg.max_retries))

    if cot_sentiment_index_rolling_weeks < 2:
        raise ValueError(
            "'cftc_cot_monitor.cot_sentiment_index_rolling_weeks' must be >= 2, "
            f"got {cot_sentiment_index_rolling_weeks}."
        )
    if cot_min_periods < 2:
        raise ValueError(f"'cftc_cot_monitor.cot_min_periods' must be >= 2, got {cot_min_periods}.")
    if zscore_ddof < 0:
        raise ValueError(f"'cftc_cot_monitor.zscore_ddof' must be >= 0, got {zscore_ddof}.")
    if page_size < 1:
        raise ValueError(f"'cftc_cot_monitor.page_size' must be >= 1, got {page_size}.")
    if request_timeout < 1:
        raise ValueError(f"'cftc_cot_monitor.request_timeout' must be >= 1, got {request_timeout}.")
    if max_retries < 1:
        raise ValueError(f"'cftc_cot_monitor.max_retries' must be >= 1, got {max_retries}.")

    raw_contracts = raw.get("contracts")
    if "contract_mapping_path" in raw:
        contract_mapping_path = _coerce_optional_str(raw.get("contract_mapping_path"))
    elif raw_contracts is not None:
        contract_mapping_path = None
    else:
        contract_mapping_path = "data_source_tool/cftc_contract_mapping.json"

    if raw_contracts is not None:
        contracts = parse_cftc_contracts(raw_contracts)
    elif contract_mapping_path is not None:
        contracts = load_cftc_contract_mapping(contract_mapping_path, config_dir=config_dir)
    else:
        contracts = ()

    return CFTCCOTBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        output_dir=output_dir,
        long_output_path=long_out,
        wide_output_path=wide_out,
        cftc_source_config_path=cftc_src_cfg_path,
        tff_dataset_id=_coerce_optional_str(raw.get("tff_dataset_id")) or cftc_tool_cfg.tff_dataset_id,
        disaggregated_dataset_id=(
            _coerce_optional_str(raw.get("disaggregated_dataset_id"))
            or cftc_tool_cfg.disaggregated_dataset_id
        ),
        base_url=(
            _coerce_optional_str(raw.get("base_url"))
            or cftc_tool_cfg.base_url
        ),
        report_types=_normalize_cftc_report_types(raw.get("report_types")),
        include_optional_contracts=bool(raw.get("include_optional_contracts", True)),
        tff_codes=_normalize_optional_code_list(raw.get("tff_codes"), "cftc_cot_monitor.tff_codes"),
        disaggregated_codes=_normalize_optional_code_list(
            raw.get("disaggregated_codes"), "cftc_cot_monitor.disaggregated_codes"
        ),
        contract_mapping_path=contract_mapping_path,
        contracts=contracts,
        cot_sentiment_index_rolling_weeks=cot_sentiment_index_rolling_weeks,
        cot_min_periods=cot_min_periods,
        zscore_ddof=zscore_ddof,
        page_size=page_size,
        request_timeout=request_timeout,
        max_retries=max_retries,
        user_agent=(
            _coerce_optional_str(raw.get("user_agent"))
            or cftc_tool_cfg.user_agent
        ),
    )


def _coerce_str_list(raw_val: Any, field_name: str) -> List[str]:
    if raw_val is None:
        return []
    if not isinstance(raw_val, list):
        raise ValueError(f"'{field_name}' must be a list of strings.")
    return [str(item).strip() for item in raw_val if str(item).strip()]


def _parse_source_channels(
    raw_channels: Any,
    context_label: str,
) -> List[Crawl4AISourceChannelConfig]:
    if raw_channels is None:
        return []
    if not isinstance(raw_channels, list):
        raise ValueError(f"'{context_label}' must be a list of channel objects.")

    channels: List[Crawl4AISourceChannelConfig] = []
    for idx, ch in enumerate(raw_channels):
        if not isinstance(ch, dict):
            raise ValueError(f"'{context_label}[{idx}]' must be a JSON object.")
        ch_schema = ch.get("css_schema")
        if ch_schema is not None and not isinstance(ch_schema, dict):
            raise ValueError(
                f"'{context_label}[{idx}].css_schema' must be a JSON object or null."
            )
        ch_filter = ch.get("filter_by_keywords")
        ch_headlines = ch.get("headlines_only")
        ch_max_links = ch.get("max_links")
        channels.append(
            Crawl4AISourceChannelConfig(
                name=_coerce_optional_str(ch.get("name")),
                fetch_mode=(_coerce_optional_str(ch.get("fetch_mode")) or "html").lower(),
                urls=_coerce_str_list(ch.get("urls"), f"{context_label}[{idx}].urls"),
                keywords=_coerce_str_list(
                    ch.get("keywords"), f"{context_label}[{idx}].keywords"
                ),
                search_url_templates=_coerce_str_list(
                    ch.get("search_url_templates"),
                    f"{context_label}[{idx}].search_url_templates",
                ),
                enabled=bool(ch.get("enabled", True)),
                css_schema=ch_schema,
                css_selector=_coerce_optional_str(ch.get("css_selector")),
                follow_links=bool(ch.get("follow_links", False)),
                link_url_pattern=_coerce_optional_str(ch.get("link_url_pattern")),
                max_links=int(ch_max_links) if ch_max_links is not None else None,
                filter_by_keywords=bool(ch_filter) if ch_filter is not None else None,
                headlines_only=bool(ch_headlines) if ch_headlines is not None else None,
                notes=_coerce_optional_str(ch.get("notes")),
            )
        )
    return channels


def _parse_source_entries(
    raw_sources: Any,
    default_kind: str,
    context_label: str,
) -> List[Crawl4AISourceConfig]:
    if raw_sources is None:
        return []
    if not isinstance(raw_sources, list):
        raise ValueError(f"'{context_label}' must be a list of source objects.")

    sources: List[Crawl4AISourceConfig] = []
    for idx, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            raise ValueError(f"'{context_label}[{idx}]' must be a JSON object.")
        src_name = _coerce_optional_str(entry.get("name"))
        if not src_name:
            raise ValueError(f"'{context_label}[{idx}].name' is required.")
        css_schema = entry.get("css_schema")
        if css_schema is not None and not isinstance(css_schema, dict):
            raise ValueError(
                f"'{context_label}[{idx}].css_schema' must be a JSON object or null."
            )
        src_filter = entry.get("filter_by_keywords")
        channels = _parse_source_channels(
            entry.get("channels"), f"{context_label}[{idx}].channels"
        )
        sources.append(
            Crawl4AISourceConfig(
                name=src_name,
                kind=(_coerce_optional_str(entry.get("kind")) or default_kind).lower(),
                short_name=_coerce_optional_str(entry.get("short_name")),
                fetch_mode=(_coerce_optional_str(entry.get("fetch_mode")) or "html").lower(),
                weight=float(entry.get("weight", 1.0)),
                urls=_coerce_str_list(entry.get("urls"), f"{context_label}[{idx}].urls"),
                keywords=_coerce_str_list(
                    entry.get("keywords"), f"{context_label}[{idx}].keywords"
                ),
                search_url_templates=_coerce_str_list(
                    entry.get("search_url_templates"),
                    f"{context_label}[{idx}].search_url_templates",
                ),
                enabled=bool(entry.get("enabled", True)),
                css_schema=css_schema,
                css_selector=_coerce_optional_str(entry.get("css_selector")),
                follow_links=bool(entry.get("follow_links", False)),
                link_url_pattern=_coerce_optional_str(entry.get("link_url_pattern")),
                max_links=int(entry.get("max_links", 10)),
                filter_by_keywords=bool(src_filter) if src_filter is not None else None,
                headlines_only=bool(entry.get("headlines_only", False)),
                notes=_coerce_optional_str(entry.get("notes")),
                pull_method=(_coerce_optional_str(entry.get("pull_method")) or "url").lower(),
                channels=channels,
            )
        )
    return sources


def load_news_threads_sources_metadata(
    metadata_path: Union[str, Path],
    config_dir: Optional[Path] = None,
    default_kind: str = "news",
    return_urls: bool = False,
) -> Union[List[Crawl4AISourceConfig], Tuple[List[Crawl4AISourceConfig], List[str]]]:
    """Load source definitions, weights, search engines, and optional direct URLs from metadata JSON."""
    candidate = Path(metadata_path)
    if not candidate.is_file() and not candidate.is_absolute():
        if config_dir is not None and (Path(config_dir) / candidate).is_file():
            candidate = Path(config_dir) / candidate
        elif (Path("data_source_tool") / candidate).is_file():
            candidate = Path("data_source_tool") / candidate
    raw = load_json_config(candidate)

    direct_urls = _coerce_str_list(raw.get("urls"), f"{candidate}.urls")

    raw_list: List[Dict[str, Any]] = []
    if "sources" in raw and isinstance(raw.get("sources"), list):
        raw_list.extend(raw["sources"])
    for group_key, fallback_kind, fallback_method in (
        ("news", "news", "url"),
        ("threads", "thread", "url"),
        ("search_engines", "news", "keyword"),
    ):
        group_val = raw.get(group_key)
        if group_val is None:
            continue
        if not isinstance(group_val, list):
            raise ValueError(f"Metadata group '{group_key}' in {candidate} must be a list.")
        for item in group_val:
            if isinstance(item, dict):
                patched = dict(item)
                if "kind" not in patched:
                    patched["kind"] = fallback_kind
                if "pull_method" not in patched:
                    patched["pull_method"] = fallback_method
                item = patched
            raw_list.append(item)

    parsed_sources = _parse_source_entries(
        raw_list, default_kind=default_kind, context_label=str(candidate)
    )
    if return_urls:
        return parsed_sources, direct_urls
    return parsed_sources


def parse_news_threads_crawler_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> NewsThreadsCrawlerBlockConfig:
    """Parse and validate the news_threads_crawler JSON config block."""
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError("'news_threads_crawler' config block must be a JSON object.")

    start_str = _coerce_optional_str(raw.get("start_date"))
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, "news_threads_crawler.start_date")
    end_dt = parse_date_str(end_str, "news_threads_crawler.end_date")
    _validate_date_range(start_dt, end_dt, "news_threads_crawler")

    default_kind = (_coerce_optional_str(raw.get("default_kind")) or "news").lower()
    if default_kind not in VALID_SOURCE_KINDS:
        raise ValueError(
            f"'news_threads_crawler.default_kind' must be one of {sorted(VALID_SOURCE_KINDS)}, "
            f"got {default_kind!r}."
        )

    snippet_max_chars = int(raw.get("snippet_max_chars", 280))
    page_timeout_ms = int(raw.get("page_timeout_ms", 30000))
    word_count_threshold = int(raw.get("word_count_threshold", 10))
    max_concurrent = int(raw.get("max_concurrent", 5))
    if snippet_max_chars < 1:
        raise ValueError("'news_threads_crawler.snippet_max_chars' must be >= 1.")
    if page_timeout_ms < 100:
        raise ValueError("'news_threads_crawler.page_timeout_ms' must be >= 100.")
    if word_count_threshold < 0:
        raise ValueError("'news_threads_crawler.word_count_threshold' must be >= 0.")
    if max_concurrent < 1:
        raise ValueError("'news_threads_crawler.max_concurrent' must be >= 1.")

    sources_metadata_path = _coerce_optional_str(raw.get("sources_metadata_path"))
    if sources_metadata_path:
        all_entries, metadata_urls = load_news_threads_sources_metadata(
            sources_metadata_path,
            config_dir=config_dir,
            default_kind=default_kind,
            return_urls=True,
        )
    else:
        all_entries, metadata_urls = [], []

    sources = [s for s in all_entries if s.pull_method != "keyword"]
    search_engines = [s for s in all_entries if s.pull_method == "keyword"]
    merged_urls = list(dict.fromkeys(metadata_urls))

    raw_se = raw.get("search_engines")
    search_engine_overrides: Optional[Dict[str, bool]] = None
    if isinstance(raw_se, dict):
        search_engine_overrides = {str(k): bool(v) for k, v in raw_se.items()}
    elif isinstance(raw_se, list):
        selected = {str(x).strip() for x in raw_se if str(x).strip()}
        search_engine_overrides = {eng.name: (eng.name in selected) for eng in search_engines}
    elif raw_se is not None:
        raise ValueError(
            "'news_threads_crawler.search_engines' must be an object of {engine: bool} or list of engine names."
        )

    return NewsThreadsCrawlerBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        previous_output_json_path=_coerce_optional_str(raw.get("previous_output_json_path")),
        output_json_path=_coerce_optional_str(raw.get("output_json_path")),
        previous_output_csv_path=_coerce_optional_str(raw.get("previous_output_csv_path")),
        output_csv_path=_coerce_optional_str(raw.get("output_csv_path")),
        sources_metadata_path=sources_metadata_path,
        default_kind=default_kind,
        crawl_url_sources=bool(raw.get("crawl_url_sources", True)),
        keyword_search_enabled=bool(raw.get("keyword_search_enabled", True)),
        urls=merged_urls,
        keywords=_coerce_str_list(raw.get("keywords"), "news_threads_crawler.keywords"),
        search_url_templates=_coerce_str_list(
            raw.get("search_url_templates"), "news_threads_crawler.search_url_templates"
        ),
        sources=sources,
        search_engines=search_engines,
        search_engine_overrides=search_engine_overrides,
        include_live_content=bool(raw.get("include_live_content", True)),
        include_snippets=bool(raw.get("include_snippets", True)),
        snippet_max_chars=snippet_max_chars,
        keep_undated_items=bool(raw.get("keep_undated_items", True)),
        filter_by_keywords=bool(raw.get("filter_by_keywords", False)),
        headless=bool(raw.get("headless", True)),
        enable_stealth=bool(raw.get("enable_stealth", True)),
        user_agent=_coerce_optional_str(raw.get("user_agent")),
        storage_state_path=_coerce_optional_str(raw.get("storage_state_path")),
        use_persistent_context=bool(raw.get("use_persistent_context", False)),
        user_data_dir=_coerce_optional_str(raw.get("user_data_dir")),
        page_timeout_ms=page_timeout_ms,
        delay_before_return_html=float(raw.get("delay_before_return_html", 2.0)),
        wait_until=_coerce_optional_str(raw.get("wait_until")) or "domcontentloaded",
        word_count_threshold=word_count_threshold,
        bypass_cache=bool(raw.get("bypass_cache", True)),
        max_concurrent=max_concurrent,
        archive_dir=_coerce_optional_str(raw.get("archive_dir")),
        archive_filename_template=_coerce_optional_str(raw.get("archive_filename_template")),
        use_existing_crawled_data=bool(raw.get("use_existing_crawled_data", False)),
        reuse_existing_only=bool(raw.get("reuse_existing_only", False)),
        existing_crawled_dir=_coerce_optional_str(raw.get("existing_crawled_dir")),
        history_parquet_path=_coerce_optional_str(raw.get("history_parquet_path")),
    )


def _parse_analyzer_models(raw_models: Any) -> Dict[str, SentimentModelConfig]:
    if raw_models is None:
        return {}
    if not isinstance(raw_models, dict):
        raise ValueError("'news_threads_analyzer.models' must be a JSON object.")

    parsed: Dict[str, SentimentModelConfig] = {}
    for key, val in raw_models.items():
        if not isinstance(val, dict):
            raise ValueError(f"'news_threads_analyzer.models.{key}' must be a JSON object.")
        backend = (_coerce_optional_str(val.get("backend")) or "").lower()
        model_name = _coerce_optional_str(val.get("model_name"))
        if not backend:
            raise ValueError(f"'news_threads_analyzer.models.{key}.backend' is required.")
        if not model_name:
            raise ValueError(f"'news_threads_analyzer.models.{key}.model_name' is required.")
        batch_size = int(val.get("batch_size", 16))
        max_chars = int(val.get("max_chars", 1500))
        timeout_sec = int(val.get("timeout_sec", 30))
        max_retries = int(val.get("max_retries", 3))
        retry_backoff_sec = float(val.get("retry_backoff_sec", 1.5))
        if batch_size < 1 or max_chars < 1 or timeout_sec < 1:
            raise ValueError(
                f"'news_threads_analyzer.models.{key}' batch_size, max_chars, timeout_sec must be >= 1."
            )
        if max_retries < 0 or retry_backoff_sec < 0:
            raise ValueError(
                f"'news_threads_analyzer.models.{key}' max_retries and retry_backoff_sec must be >= 0."
            )
        parsed[str(key)] = SentimentModelConfig(
            name=str(key),
            backend=backend,
            model_name=model_name,
            enabled=bool(val.get("enabled", True)),
            api_key=_coerce_optional_str(val.get("api_key")),
            api_key_env=_coerce_optional_str(val.get("api_key_env")),
            batch_size=batch_size,
            max_chars=max_chars,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )
    return parsed


def parse_news_threads_analyzer_config(
    raw_block: Optional[Dict[str, Any]],
    fallback_crawler_cfg: Optional[NewsThreadsCrawlerBlockConfig] = None,
    config_dir: Optional[Path] = None,
) -> NewsThreadsAnalyzerBlockConfig:
    """Parse and validate the news_threads_analyzer JSON config block."""
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError("'news_threads_analyzer' config block must be a JSON object.")

    if "crawler" in raw and raw.get("crawler") is not None:
        crawler_cfg = parse_news_threads_crawler_config(raw.get("crawler"), config_dir=config_dir)
    elif fallback_crawler_cfg is not None:
        crawler_cfg = fallback_crawler_cfg
    else:
        crawler_cfg = NewsThreadsCrawlerBlockConfig()

    start_str = _coerce_optional_str(raw.get("start_date"))
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, "news_threads_analyzer.start_date")
    end_dt = parse_date_str(end_str, "news_threads_analyzer.end_date")
    _validate_date_range(start_dt, end_dt, "news_threads_analyzer")

    prev_path = _coerce_optional_str(raw.get("previous_output_path"))
    per_source_prev_path = _coerce_optional_str(raw.get("per_source_previous_output_path"))

    return NewsThreadsAnalyzerBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        previous_output_path=prev_path,
        nssi_output_path=_coerce_optional_str(raw.get("nssi_output_path")),
        per_source_previous_output_path=per_source_prev_path,
        per_source_nssi_output_path=_coerce_optional_str(raw.get("per_source_nssi_output_path")),
        sentiment_labels_path=_coerce_optional_str(raw.get("sentiment_labels_path")),
        log_path=_coerce_optional_str(raw.get("log_path")),
        models=_parse_analyzer_models(raw.get("models")),
        crawler=crawler_cfg,
    )


def parse_occ_option_positioning_config(
    raw_block: Optional[Dict[str, Any]],
    config_dir: Optional[Path] = None,
) -> OCCOptionPositioningBlockConfig:
    """Parse and validate the occ_option_positioning JSON config block."""
    raw = raw_block or {}
    if not isinstance(raw, dict):
        raise ValueError("'occ_option_positioning' config block must be a JSON object.")

    start_str = _coerce_optional_str(raw.get("start_date"))
    end_str = _coerce_optional_str(raw.get("end_date"))
    start_dt = parse_date_str(start_str, "occ_option_positioning.start_date")
    end_dt = parse_date_str(end_str, "occ_option_positioning.end_date")
    _validate_date_range(start_dt, end_dt, "occ_option_positioning")

    occ_source_config_path = _resolve_tool_cfg_path(
        raw,
        "occ_source_config_path",
        DEFAULT_OCC_SOURCE_CONFIG_PATH,
        config_dir=config_dir,
    )

    raw_mapping = raw.get("option_mapping")
    if "option_mapping_path" in raw:
        option_mapping_path = _coerce_optional_str(raw.get("option_mapping_path"))
        if (
            option_mapping_path is not None
            and config_dir is not None
            and not Path(option_mapping_path).is_absolute()
        ):
            rel = config_dir / option_mapping_path
            if rel.is_file():
                option_mapping_path = str(rel)
    elif raw_mapping is not None:
        option_mapping_path = None
    else:
        option_mapping_path = _resolve_tool_cfg_path(
            raw,
            "option_mapping_path",
            DEFAULT_OCC_OPTION_MAPPING_PATH,
            config_dir=config_dir,
        )

    if raw_mapping is not None:
        option_specs = parse_occ_option_mapping(raw_mapping)
    elif option_mapping_path is not None:
        option_specs = load_occ_option_mapping(option_mapping_path, config_dir=config_dir)
    else:
        option_specs = ()

    raw_asset_types = raw.get("asset_types")
    asset_types: Optional[Tuple[str, ...]] = None
    if raw_asset_types is not None:
        if not isinstance(raw_asset_types, list):
            raise ValueError("'occ_option_positioning.asset_types' must be a list of strings.")
        cleaned_types = tuple(
            dict.fromkeys(str(t).strip().lower() for t in raw_asset_types if str(t).strip())
        )
        asset_types = cleaned_types if cleaned_types else None

    output_dir = _coerce_optional_str(raw.get("output_dir")) or "outputs"
    daily_template = (
        _coerce_optional_str(raw.get("daily_filename_template"))
        or DEFAULT_OCC_DAILY_OUTPUT_TEMPLATE
    )
    exp_template = (
        _coerce_optional_str(raw.get("expiration_filename_template"))
        or DEFAULT_OCC_EXPIRATION_OUTPUT_TEMPLATE
    )

    prev_raw = raw.get("previous_output_paths") or {}
    if not isinstance(prev_raw, dict):
        raise ValueError("'occ_option_positioning.previous_output_paths' must be a JSON object.")
    prev_paths: Dict[str, Dict[str, str]] = {}
    for asset_key, entry in prev_raw.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"'occ_option_positioning.previous_output_paths.{asset_key}' must be a JSON object."
            )
        norm_key = str(asset_key).strip().lower()
        clean_entry: Dict[str, str] = {}
        for kind in ("daily", "expiration"):
            val = _coerce_optional_str(entry.get(kind))
            if val is not None:
                clean_entry[kind] = val
        prev_paths[norm_key] = clean_entry

    return OCCOptionPositioningBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        occ_source_config_path=occ_source_config_path,
        option_mapping_path=option_mapping_path,
        option_specs=option_specs,
        asset_types=asset_types,
        output_dir=output_dir,
        daily_filename_template=daily_template,
        expiration_filename_template=exp_template,
        previous_output_paths=prev_paths,
    )


def parse_pension_rebalancing_config(
    raw: Any,
    config_dir: Optional[Path] = None,
) -> PensionRebalancingBlockConfig:
    """Parse and validate the pension_rebalancing pipeline block."""
    if raw is None:
        return PensionRebalancingBlockConfig(enabled=False)
    if not isinstance(raw, dict):
        raise ValueError("'pension_rebalancing' must be a JSON object.")

    start_str = _coerce_optional_str(raw.get("start_date")) or "2024-01-01"
    end_str = _coerce_optional_str(raw.get("end_date"))
    _validate_date_range(
        parse_date_str(start_str, "pension_rebalancing.start_date"),
        parse_date_str(end_str, "pension_rebalancing.end_date"),
        "pension_rebalancing",
    )

    def _resolve_opt_path(key: str, default_val: Optional[str]) -> Optional[str]:
        val = _coerce_optional_str(raw.get(key)) if key in raw else default_val
        if val is None or config_dir is None:
            return val
        p = Path(val)
        if not p.is_absolute() and not p.is_file() and (config_dir / p).is_file():
            return str(config_dir / p)
        return val

    prev_raw = raw.get("previous_output_paths") or {}
    if not isinstance(prev_raw, dict):
        raise ValueError("'pension_rebalancing.previous_output_paths' must be a JSON object.")
    prev_paths = {
        str(k).strip(): str(v).strip()
        for k, v in prev_raw.items()
        if str(k).strip() and v is not None and str(v).strip()
    }

    default_out = {
        "quarterly_holdings": "outputs/pension_z1_holdings_quarterly.csv",
        "rebalancing_pressure": "outputs/pension_rebalancing_pressure.csv",
    }
    out_raw = raw.get("output_paths")
    if out_raw is None:
        out_paths = dict(default_out)
    else:
        if not isinstance(out_raw, dict):
            raise ValueError("'pension_rebalancing.output_paths' must be a JSON object.")
        out_paths = dict(default_out)
        for k, v in out_raw.items():
            if str(k).strip() and v is not None and str(v).strip():
                out_paths[str(k).strip()] = str(v).strip()

    bp_raw = raw.get("benchmark_proxies")
    bp: Optional[Dict[str, Optional[str]]] = None
    if bp_raw is not None:
        if not isinstance(bp_raw, dict):
            raise ValueError("'pension_rebalancing.benchmark_proxies' must be a JSON object.")
        bp = {str(k).strip(): _coerce_optional_str(v) for k, v in bp_raw.items() if str(k).strip()}

    ov_raw = raw.get("target_weights_override")
    ov: Optional[Dict[str, Optional[Dict[str, float]]]] = None
    if ov_raw is not None:
        if not isinstance(ov_raw, dict):
            raise ValueError("'pension_rebalancing.target_weights_override' must be a JSON object.")
        ov = {}
        for bucket, w_obj in ov_raw.items():
            bkey = str(bucket).strip()
            if not bkey:
                continue
            if w_obj is None:
                ov[bkey] = None
            elif isinstance(w_obj, dict):
                ov[bkey] = {str(ak).strip(): float(av) for ak, av in w_obj.items() if str(ak).strip()}
            else:
                raise ValueError(
                    f"'pension_rebalancing.target_weights_override.{bkey}' must be a JSON object or null."
                )

    part_raw = raw.get("rebalance_participation")
    part: Optional[Dict[str, float]] = None
    if part_raw is not None:
        if not isinstance(part_raw, dict):
            raise ValueError("'pension_rebalancing.rebalance_participation' must be a JSON object.")
        part = {str(k).strip(): float(v) for k, v in part_raw.items() if str(k).strip() and v is not None}

    return PensionRebalancingBlockConfig(
        enabled=bool(raw.get("enabled", True)),
        start_date=start_str,
        end_date=end_str,
        previous_output_paths=prev_paths,
        output_paths=out_paths,
        warmup_days=int(raw.get("warmup_days", 400)),
        fed_config_path=_resolve_opt_path("fed_config_path", "data_source_tool/fed_source_config.json"),
        ppd_config_path=_resolve_opt_path("ppd_config_path", DEFAULT_PPD_SOURCE_CONFIG_PATH),
        sec_pension_config_path=_resolve_opt_path(
            "sec_pension_config_path", DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH
        ),
        yfinance_config_path=_resolve_opt_path("yfinance_config_path", "data_source_tool/yfinance_source_config.json"),
        mapping_path=_resolve_opt_path("mapping_path", DEFAULT_PENSION_MAPPING_PATH),
        benchmark_proxies=bp,
        target_weights_override=ov,
        rebalance_participation=part,
        drift_band_bps=float(raw["drift_band_bps"]) if raw.get("drift_band_bps") is not None else None,
        use_ppd_targets=bool(raw["use_ppd_targets"]) if raw.get("use_ppd_targets") is not None else None,
        use_sec_targets=bool(raw["use_sec_targets"]) if raw.get("use_sec_targets") is not None else None,
        z_window_daily=int(raw["z_window_daily"]) if raw.get("z_window_daily") is not None else None,
        z_clip=float(raw["z_clip"]) if raw.get("z_clip") is not None else None,
        z_min_periods_divisor=(
            int(raw["z_min_periods_divisor"]) if raw.get("z_min_periods_divisor") is not None else None
        ),
        z_min_periods_floor=(
            int(raw["z_min_periods_floor"]) if raw.get("z_min_periods_floor") is not None else None
        ),
        month_end_window_days=(
            int(raw["month_end_window_days"]) if raw.get("month_end_window_days") is not None else None
        ),
        quarter_end_window_days=(
            int(raw["quarter_end_window_days"]) if raw.get("quarter_end_window_days") is not None else None
        ),
    )


def parse_pipeline_config(config_path: Union[str, Path]) -> PipelineConfig:
    """Load and parse a full pipeline JSON configuration file."""
    path = Path(config_path)
    raw = load_json_config(path)
    cfg_dir = path.parent

    etf_market_cfg = parse_etf_market_daily_config(raw.get("etf_market_daily"), config_dir=cfg_dir)
    etf_flow_cfg = parse_etf_flow_daily_config(raw.get("etf_flow_daily"), config_dir=cfg_dir)
    fred_index_cfg = parse_fred_index_daily_config(raw.get("fred_index_daily"), config_dir=cfg_dir)
    fred_banking_cfg = parse_fred_fed_banking_config(
        raw.get("fred_fed_banking_money_supply"), config_dir=cfg_dir
    )
    fred_hh_liq_cfg = parse_fred_household_liquidity_config(
        raw.get("fred_household_liquidity_leverage"), config_dir=cfg_dir
    )
    fred_hh_inv_cfg = parse_fred_household_investment_config(
        raw.get("fred_household_investment"), config_dir=cfg_dir
    )
    finra_margin_cfg = parse_finra_margin_config(
        raw.get("finra_monthly_margin_and_cash"), config_dir=cfg_dir
    )
    finra_short_cfg = parse_finra_short_volume_config(
        raw.get("finra_daily_short_sale_volume"), config_dir=cfg_dir
    )
    ici_cfg = parse_ici_fund_flows_config(raw.get("ici_fund_flows"), config_dir=cfg_dir)
    rss_cfg = parse_tradition_rss_sentiment_config(raw.get("tradition_rss_news_sentiment"))

    vwap_cfg = parse_index_vwap_config(raw.get("index_vwap_calculator"), config_dir=cfg_dir)
    cftc_cfg = parse_cftc_cot_config(raw.get("cftc_cot_monitor"), config_dir=cfg_dir)
    news_crawler_cfg = parse_news_threads_crawler_config(
        raw.get("news_threads_crawler"),
        config_dir=cfg_dir,
    )
    news_analyzer_cfg = parse_news_threads_analyzer_config(
        raw.get("news_threads_analyzer"),
        fallback_crawler_cfg=news_crawler_cfg,
        config_dir=cfg_dir,
    )
    occ_cfg = parse_occ_option_positioning_config(
        raw.get("occ_option_positioning"),
        config_dir=cfg_dir,
    )
    pension_cfg = parse_pension_rebalancing_config(
        raw.get("pension_rebalancing"),
        config_dir=cfg_dir,
    )

    default_blocks = [
        "etf_market_daily",
        "etf_flow_daily",
        "fred_index_daily",
        "fred_fed_banking_money_supply",
        "fred_household_liquidity_leverage",
        "fred_household_investment",
        "finra_monthly_margin_and_cash",
        "finra_daily_short_sale_volume",
        "ici_fund_flows",
        "tradition_rss_news_sentiment",
        "index_vwap_calculator",
        "cftc_cot_monitor",
    ]
    blocks_raw = raw.get("blocks_to_run", default_blocks)
    if not isinstance(blocks_raw, list):
        raise ValueError("'blocks_to_run' must be a list of block names.")
    valid_names = set(default_blocks) | {
        "news_threads_analyzer",
        "occ_option_positioning",
        "pension_rebalancing",
    }
    blocks: List[str] = []
    for item in blocks_raw:
        name = str(item).strip()
        if name not in valid_names:
            raise ValueError(f"Unknown block name in 'blocks_to_run': {name!r}. Valid: {sorted(valid_names)}")
        if name not in blocks:
            blocks.append(name)

    return PipelineConfig(
        config_path=str(config_path),
        blocks_to_run=blocks,
        etf_market_daily=etf_market_cfg,
        etf_flow_daily=etf_flow_cfg,
        fred_index_daily=fred_index_cfg,
        fred_fed_banking_money_supply=fred_banking_cfg,
        fred_household_liquidity_leverage=fred_hh_liq_cfg,
        fred_household_investment=fred_hh_inv_cfg,
        finra_monthly_margin_and_cash=finra_margin_cfg,
        finra_daily_short_sale_volume=finra_short_cfg,
        ici_fund_flows=ici_cfg,
        tradition_rss_news_sentiment=rss_cfg,
        index_vwap_calculator=vwap_cfg,
        cftc_cot_monitor=cftc_cfg,
        news_threads_crawler=news_crawler_cfg,
        news_threads_analyzer=news_analyzer_cfg,
        occ_option_positioning=occ_cfg,
        pension_rebalancing=pension_cfg,
    )


def to_etf_market_daily_config(
    block: ETFMarketDailyBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> ETFMarketDailyConfig:
    return ETFMarketDailyConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        etf_market_previous_output_path=block.etf_market_previous_output_path,
        etf_market_output_path=block.etf_market_output_path,
        etf_aggregates_previous_output_path=block.etf_aggregates_previous_output_path,
        etf_aggregates_output_path=block.etf_aggregates_output_path,
        warmup_days=block.warmup_days,
        z_window_daily=block.z_window_daily,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        ret_window_days=block.ret_window_days,
        rvol_window_days=block.rvol_window_days,
        rvol_min_periods=block.rvol_min_periods,
        trading_days_per_year=block.trading_days_per_year,
        yfinance_config_path=block.yfinance_config_path,
        etf_mapping_path=block.etf_mapping_path,
        etf_specs=block.etf_specs,
    )


def to_etf_flow_daily_config(
    block: ETFFlowDailyBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> ETFFlowDailyConfig:
    return ETFFlowDailyConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        etf_flow_cash_previous_output_path=block.etf_flow_cash_previous_output_path,
        etf_flow_cash_output_path=block.etf_flow_cash_output_path,
        etf_flow_non_cash_previous_output_path=block.etf_flow_non_cash_previous_output_path,
        etf_flow_non_cash_output_path=block.etf_flow_non_cash_output_path,
        warmup_days=block.warmup_days,
        z_window_daily=block.z_window_daily,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        ret_window_days=block.ret_window_days,
        yfinance_config_path=block.yfinance_config_path,
        holdings_config_path=block.holdings_config_path,
        etf_mapping_path=block.etf_mapping_path,
        etf_specs=block.etf_specs,
        rule_6c11_sources=dict(block.rule_6c11_sources),
    )


def to_fred_index_daily_config(
    block: FREDIndexDailyBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FREDIndexDailyConfig:
    return FREDIndexDailyConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        z_window_daily=block.z_window_daily,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        ret_window_days=block.ret_window_days,
        rvol_window_days=block.rvol_window_days,
        trading_days_per_year=block.trading_days_per_year,
        fed_config_path=block.fed_config_path,
        vol_tickers=list(block.index_tickers.vol_tickers),
        rates_tickers=list(block.index_tickers.rates_tickers),
        equity_tickers=list(block.index_tickers.equity_tickers),
        credit_tickers=list(block.index_tickers.credit_tickers),
        commodity_tickers=list(block.index_tickers.commodity_tickers),
        currency_tickers=list(block.index_tickers.currency_tickers),
    )


def to_fred_fed_banking_config(
    block: FREDFedBankingBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FREDFedBankingConfig:
    return FREDFedBankingConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        fred_slow_diff_periods=block.fred_slow_diff_periods,
        fed_config_path=block.fed_config_path,
    )


def to_fred_household_liquidity_config(
    block: FREDHouseholdLiquidityBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FREDHouseholdLiquidityConfig:
    return FREDHouseholdLiquidityConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        z_window_slow=block.z_window_slow,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        fred_slow_diff_periods=block.fred_slow_diff_periods,
        fed_config_path=block.fed_config_path,
    )


def to_fred_household_investment_config(
    block: FREDHouseholdInvestmentBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FREDHouseholdInvestmentConfig:
    return FREDHouseholdInvestmentConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        fed_config_path=block.fed_config_path,
    )


def to_finra_margin_config(
    block: FINRAMarginBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FINRAMarginConfig:
    return FINRAMarginConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        finra_config_path=block.finra_config_path,
    )


def to_finra_short_volume_config(
    block: FINRAShortVolumeBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> FINRAShortVolumeConfig:
    return FINRAShortVolumeConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        z_window_daily=block.z_window_daily,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        finra_config_path=block.finra_config_path,
        etf_mapping_path=block.etf_mapping_path,
        etf_specs=block.etf_specs,
    )


def to_ici_fund_flows_config(
    block: ICIFundFlowsBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> ICIFundFlowsConfig:
    return ICIFundFlowsConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        warmup_days=block.warmup_days,
        z_window_slow=block.z_window_slow,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        ici_ma_window=block.ici_ma_window,
        ici_ma_min_periods=block.ici_ma_min_periods,
        ici_config_path=block.ici_config_path,
    )


def to_tradition_rss_sentiment_config(
    block: TraditionRSSSentimentBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> TraditionRSSSentimentConfig:
    return TraditionRSSSentimentConfig(
        start_date=start_date_override or block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_path=block.previous_output_path,
        output_path=block.output_path,
        sentiment=block.sentiment,
    )


def to_vwap_config(
    block: IndexVWAPBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> VWAPConfig:
    """Convert an IndexVWAPBlockConfig into a VWAPConfig instance."""
    return VWAPConfig(
        index_specs=block.index_specs,
        index_mapping_path=block.index_mapping_path,
        holdings_urls=dict(block.holdings_urls),
        holdings_config_path=block.holdings_config_path,
        yfinance_config_path=block.yfinance_config_path,
        output_filenames=dict(block.output_filenames),
        previous_output_paths={k: dict(v) for k, v in block.previous_output_paths.items()},
        intervals=block.intervals,
        include_proxy=block.include_proxy,
        top_n=block.top_n,
        period_daily=block.period_daily,
        period_intraday=block.period_intraday,
        start_date=start_date_override if start_date_override is not None else block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        auto_adjust=block.auto_adjust,
        normalize_components_weight=block.normalize_components_weight,
        market_tz=block.market_tz,
        download_batch_size=block.download_batch_size,
        request_timeout=block.request_timeout,
        output_dir=block.output_dir,
        user_agent=block.user_agent,
    )


def to_cftc_cot_config(
    block: CFTCCOTBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> CFTCCOTConfig:
    """Convert a CFTCCOTBlockConfig into a CFTCCOTConfig instance."""
    return CFTCCOTConfig(
        start_date=start_date_override if start_date_override is not None else block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        cftc_source_config_path=block.cftc_source_config_path,
        tff_dataset_id=block.tff_dataset_id,
        disaggregated_dataset_id=block.disaggregated_dataset_id,
        base_url=block.base_url,
        report_types=block.report_types,
        include_optional_contracts=block.include_optional_contracts,
        tff_codes=block.tff_codes,
        disaggregated_codes=block.disaggregated_codes,
        contract_mapping_path=block.contract_mapping_path,
        contracts=block.contracts,
        cot_sentiment_index_rolling_weeks=block.cot_sentiment_index_rolling_weeks,
        cot_min_periods=block.cot_min_periods,
        zscore_ddof=block.zscore_ddof,
        page_size=block.page_size,
        request_timeout=block.request_timeout,
        max_retries=block.max_retries,
        previous_output_path=block.previous_output_path,
        output_dir=block.output_dir,
        long_output_path=block.long_output_path,
        wide_output_path=block.wide_output_path,
        user_agent=block.user_agent,
    )


def to_crawl4ai_crawler_config(
    block: NewsThreadsCrawlerBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> Crawl4AICrawlerConfig:
    """Convert a NewsThreadsCrawlerBlockConfig into a Crawl4AICrawlerConfig instance."""
    return Crawl4AICrawlerConfig(
        enabled=block.enabled,
        sources=list(block.sources),
        search_engines=list(block.search_engines),
        sources_metadata_path=block.sources_metadata_path,
        urls=list(block.urls),
        keywords=list(block.keywords),
        search_url_templates=list(block.search_url_templates),
        default_kind=block.default_kind,
        crawl_url_sources=block.crawl_url_sources,
        keyword_search_enabled=block.keyword_search_enabled,
        search_engine_overrides=(
            dict(block.search_engine_overrides)
            if block.search_engine_overrides is not None
            else None
        ),
        start_date=start_date_override if start_date_override is not None else block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        include_live_content=block.include_live_content,
        include_snippets=block.include_snippets,
        snippet_max_chars=block.snippet_max_chars,
        keep_undated_items=block.keep_undated_items,
        filter_by_keywords=block.filter_by_keywords,
        headless=block.headless,
        enable_stealth=block.enable_stealth,
        user_agent=block.user_agent,
        storage_state_path=block.storage_state_path,
        use_persistent_context=block.use_persistent_context,
        user_data_dir=block.user_data_dir,
        page_timeout_ms=block.page_timeout_ms,
        delay_before_return_html=block.delay_before_return_html,
        wait_until=block.wait_until,
        word_count_threshold=block.word_count_threshold,
        bypass_cache=block.bypass_cache,
        max_concurrent=block.max_concurrent,
        archive_dir=block.archive_dir,
        archive_filename_template=block.archive_filename_template,
        use_existing_crawled_data=block.use_existing_crawled_data,
        reuse_existing_only=block.reuse_existing_only,
        existing_crawled_dir=block.existing_crawled_dir,
        history_parquet_path=block.history_parquet_path,
        previous_output_json_path=block.previous_output_json_path,
        output_json_path=block.output_json_path,
        previous_output_csv_path=block.previous_output_csv_path,
        output_csv_path=block.output_csv_path,
    )


def to_news_threads_analyzer_config(
    block: NewsThreadsAnalyzerBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> NewsThreadsAnalyzerConfig:
    """Convert a NewsThreadsAnalyzerBlockConfig into a NewsThreadsAnalyzerConfig instance."""
    resolved_start = start_date_override if start_date_override is not None else block.start_date
    resolved_end = end_date_override if end_date_override is not None else block.end_date
    crawler_cfg = to_crawl4ai_crawler_config(
        block.crawler,
        start_date_override=resolved_start,
        end_date_override=resolved_end,
    )
    return NewsThreadsAnalyzerConfig(
        start_date=resolved_start,
        end_date=resolved_end,
        previous_output_path=block.previous_output_path,
        nssi_output_path=block.nssi_output_path,
        per_source_previous_output_path=block.per_source_previous_output_path,
        per_source_nssi_output_path=block.per_source_nssi_output_path,
        sentiment_labels_path=block.sentiment_labels_path,
        log_path=block.log_path,
        models=dict(block.models),
        crawler=crawler_cfg,
    )


def to_occ_option_positioning_config(
    block: OCCOptionPositioningBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> OCCOptionPositioningConfig:
    """Convert an OCCOptionPositioningBlockConfig into an OCCOptionPositioningConfig instance."""
    return OCCOptionPositioningConfig(
        start_date=start_date_override if start_date_override is not None else block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        occ_source_config_path=block.occ_source_config_path,
        option_mapping_path=block.option_mapping_path,
        option_specs=block.option_specs,
        asset_types=block.asset_types,
        output_dir=block.output_dir,
        daily_filename_template=block.daily_filename_template,
        expiration_filename_template=block.expiration_filename_template,
        previous_output_paths={k: dict(v) for k, v in block.previous_output_paths.items()},
    )


def to_pension_rebalancing_config(
    block: PensionRebalancingBlockConfig,
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
) -> PensionRebalancingConfig:
    """Convert a PensionRebalancingBlockConfig into a PensionRebalancingConfig instance."""
    return PensionRebalancingConfig(
        start_date=start_date_override if start_date_override is not None else block.start_date,
        end_date=end_date_override if end_date_override is not None else block.end_date,
        previous_output_paths=dict(block.previous_output_paths),
        output_paths=dict(block.output_paths),
        warmup_days=block.warmup_days,
        fed_config_path=block.fed_config_path,
        ppd_config_path=block.ppd_config_path,
        sec_pension_config_path=block.sec_pension_config_path,
        yfinance_config_path=block.yfinance_config_path,
        mapping_path=block.mapping_path,
        benchmark_proxies=dict(block.benchmark_proxies) if block.benchmark_proxies is not None else None,
        target_weights_override=(
            {k: (dict(v) if isinstance(v, dict) else None) for k, v in block.target_weights_override.items()}
            if block.target_weights_override is not None
            else None
        ),
        rebalance_participation=(
            dict(block.rebalance_participation) if block.rebalance_participation is not None else None
        ),
        drift_band_bps=block.drift_band_bps,
        use_ppd_targets=block.use_ppd_targets,
        use_sec_targets=block.use_sec_targets,
        z_window_daily=block.z_window_daily,
        z_clip=block.z_clip,
        z_min_periods_divisor=block.z_min_periods_divisor,
        z_min_periods_floor=block.z_min_periods_floor,
        month_end_window_days=block.month_end_window_days,
        quarter_end_window_days=block.quarter_end_window_days,
    )
