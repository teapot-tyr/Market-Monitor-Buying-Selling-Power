from __future__ import annotations

import argparse
from typing import Any, Callable, Dict, List, Optional

from module.cftc_cot_monitor import CFTCCOTMonitor
from config_parser import (
    PipelineConfig,
    parse_pipeline_config,
    to_cftc_cot_config,
    to_etf_flow_daily_config,
    to_etf_market_daily_config,
    to_finra_margin_config,
    to_finra_short_volume_config,
    to_fred_fed_banking_config,
    to_fred_household_investment_config,
    to_fred_household_liquidity_config,
    to_fred_index_daily_config,
    to_ici_fund_flows_config,
    to_news_threads_analyzer_config,
    to_occ_option_positioning_config,
    to_pension_rebalancing_config,
    to_tradition_rss_sentiment_config,
    to_vwap_config,
)
from module.etf_flow_daily import ETFFlowDailyMonitor
from module.etf_market_daily import ETFMarketDailyMonitor
from module.finra_daily_short_sale_volume import FINRAShortVolumeMonitor
from module.finra_monthly_margin_and_cash import FINRAMarginMonitor
from module.fred_fed_banking_money_supply import FREDFedBankingMonitor
from module.fred_household_investment import FREDHouseholdInvestmentMonitor
from module.fred_household_liquidity_leverage import FREDHouseholdLiquidityMonitor
from module.fred_index_daily import FREDIndexDailyMonitor
from module.ici_fund_flows import ICIFundFlowsMonitor
from module.index_vwap_calculator import IndexVWAPCalculator
from module.news_threads_analyzer import NewsThreadsAnalyzer
from module.occ_option_positioning import OCCOptionPositioningMonitor
from module.pension_rebalancing import PensionRebalancingMonitor
from module.tradition_rss_news_sentiment import TraditionRSSSentimentMonitor

ALL_PIPELINE_BLOCKS = (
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
    "news_threads_analyzer",
    "occ_option_positioning",
    "pension_rebalancing",
)


def _run_block(
    block_name: str,
    block_cfg: Any,
    converter: Callable[[Any], Any],
    runner_cls: Any,
) -> Dict[str, object]:
    if not block_cfg.enabled:
        print(f"[{block_name}] Disabled in config; skipping.")
        return {"status": "disabled"}
    return runner_cls(converter(block_cfg)).run()


def run_pipeline(
    cfg: PipelineConfig,
    only_block: Optional[str] = None,
    only_blocks: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Parse and pass options to configured sub-modules."""
    if only_block:
        selected = [only_block]
    elif only_blocks:
        selected = list(only_blocks)
    else:
        selected = list(cfg.blocks_to_run)

    registry: Dict[str, tuple[Any, Callable[[Any], Any], Any]] = {
        "etf_market_daily": (cfg.etf_market_daily, to_etf_market_daily_config, ETFMarketDailyMonitor),
        "etf_flow_daily": (cfg.etf_flow_daily, to_etf_flow_daily_config, ETFFlowDailyMonitor),
        "fred_index_daily": (cfg.fred_index_daily, to_fred_index_daily_config, FREDIndexDailyMonitor),
        "fred_fed_banking_money_supply": (
            cfg.fred_fed_banking_money_supply,
            to_fred_fed_banking_config,
            FREDFedBankingMonitor,
        ),
        "fred_household_liquidity_leverage": (
            cfg.fred_household_liquidity_leverage,
            to_fred_household_liquidity_config,
            FREDHouseholdLiquidityMonitor,
        ),
        "fred_household_investment": (
            cfg.fred_household_investment,
            to_fred_household_investment_config,
            FREDHouseholdInvestmentMonitor,
        ),
        "finra_monthly_margin_and_cash": (
            cfg.finra_monthly_margin_and_cash,
            to_finra_margin_config,
            FINRAMarginMonitor,
        ),
        "finra_daily_short_sale_volume": (
            cfg.finra_daily_short_sale_volume,
            to_finra_short_volume_config,
            FINRAShortVolumeMonitor,
        ),
        "ici_fund_flows": (cfg.ici_fund_flows, to_ici_fund_flows_config, ICIFundFlowsMonitor),
        "tradition_rss_news_sentiment": (
            cfg.tradition_rss_news_sentiment,
            to_tradition_rss_sentiment_config,
            TraditionRSSSentimentMonitor,
        ),
        "index_vwap_calculator": (cfg.index_vwap_calculator, to_vwap_config, IndexVWAPCalculator),
        "cftc_cot_monitor": (cfg.cftc_cot_monitor, to_cftc_cot_config, CFTCCOTMonitor),
        "news_threads_analyzer": (
            cfg.news_threads_analyzer,
            to_news_threads_analyzer_config,
            NewsThreadsAnalyzer,
        ),
        "occ_option_positioning": (
            cfg.occ_option_positioning,
            to_occ_option_positioning_config,
            OCCOptionPositioningMonitor,
        ),
        "pension_rebalancing": (
            cfg.pension_rebalancing,
            to_pension_rebalancing_config,
            PensionRebalancingMonitor,
        ),
    }

    summaries: Dict[str, object] = {}
    for block_name in selected:
        entry = registry.get(block_name)
        if entry is None:
            raise ValueError(f"Unsupported pipeline block: {block_name!r}")
        block_cfg, converter, runner_cls = entry
        summaries[block_name] = _run_block(block_name, block_cfg, converter, runner_cls)

    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and incrementally update project market/flow/positioning/VWAP pipelines from JSON config."
    )
    parser.add_argument(
        "--config",
        default="pipeline_config.sample.json",
        help="Path to the JSON pipeline configuration file (default: pipeline_config.sample.json).",
    )
    parser.add_argument(
        "--block",
        nargs="+",
        choices=list(ALL_PIPELINE_BLOCKS),
        default=None,
        help="Optional subset of pipeline blocks to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = parse_pipeline_config(args.config)
    print(f"[main] Loaded config: {cfg.config_path}")
    summaries = run_pipeline(cfg, only_blocks=args.block)
    print("[main] Summary:", summaries)


if __name__ == "__main__":
    main()
