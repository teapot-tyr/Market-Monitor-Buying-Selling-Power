from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from data_source_tool.holdings_data_source import HoldingsDataSource, load_holdings_source_config
from util.math_tools import rolling_sum, rolling_zscore, signed_dollar_flow
from util.updating_utils import (
    compute_fetch_window,
    filter_long_df_by_date_col,
    merge_and_write_long_csv,
    plan_output,
)
from data_source_tool.yfinance_data_source import (
    ETFSpec,
    YFinanceDataSource,
    is_non_etf_market_symbol,
    load_etf_mapping,
    load_yfinance_source_config,
)


@dataclass
class ETFFlowDailyConfig:
    """Configuration for etf_est_flow_cash.csv and etf_est_flow_non_cash.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    etf_flow_cash_previous_output_path: Optional[str] = None
    etf_flow_cash_output_path: str = str(Path("outputs") / "etf_est_flow_cash.csv")
    etf_flow_non_cash_previous_output_path: Optional[str] = None
    etf_flow_non_cash_output_path: str = str(Path("outputs") / "etf_est_flow_non_cash.csv")
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ret_window_days: int = 5
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    holdings_config_path: Optional[str] = "data_source_tool/holdings_source_config.json"
    etf_mapping_path: Optional[str] = "data_source_tool/etf_mapping.json"
    rule_6c11_sources: Dict[str, str] = field(default_factory=dict)
    etf_specs: Tuple[ETFSpec, ...] = ()

    def resolved_etf_specs(self) -> Tuple[ETFSpec, ...]:
        if self.etf_specs:
            return self.etf_specs
        if self.etf_mapping_path and Path(self.etf_mapping_path).is_file():
            return load_etf_mapping(self.etf_mapping_path)
        return ()

    def resolved_etf_creation_modes(self) -> Dict[str, str]:
        return {spec.ticker: spec.creation_redemption_mode for spec in self.resolved_etf_specs()}

    def resolved_actual_etf_tickers(self) -> List[str]:
        return sorted(
            {
                str(spec.ticker).strip().upper()
                for spec in self.resolved_etf_specs()
                if str(spec.ticker).strip()
                and spec.creation_redemption_mode != "index"
                and not is_non_etf_market_symbol(spec.ticker)
            }
        )


class ETFFlowDailyMonitor:
    """Computes daily primary ETF dollar flows (ΔShares × Close) split into cash vs non_cash CSVs."""

    def __init__(self, config: ETFFlowDailyConfig):
        self.config = config
        self.last_etf_flows: Dict[str, pd.DataFrame] = {
            "cash": pd.DataFrame(),
            "non_cash": pd.DataFrame(),
        }

    def _get_yf_source(self) -> YFinanceDataSource:
        p = (
            self.config.yfinance_config_path
            if (self.config.yfinance_config_path and Path(self.config.yfinance_config_path).is_file())
            else None
        )
        return YFinanceDataSource(load_yfinance_source_config(p))

    def _get_holdings_source(self) -> HoldingsDataSource:
        p = (
            self.config.holdings_config_path
            if (self.config.holdings_config_path and Path(self.config.holdings_config_path).is_file())
            else None
        )
        return HoldingsDataSource(load_holdings_source_config(p))

    def fetch_etf_prices_and_shares(self, start_date: str, end_date: str) -> Dict[str, Any]:
        return self._get_yf_source().download_price_and_volume(
            tickers=self.config.resolved_actual_etf_tickers(),
            start_date=start_date,
            end_date=end_date,
            auto_adjust=True,
            etf_modes=self.config.resolved_etf_creation_modes(),
        )

    def fetch_rule_6c11_disclosures(self) -> pd.DataFrame:
        return self._get_holdings_source().fetch_rule_6c11_shares(
            rule_6c11_overrides=self.config.rule_6c11_sources,
            target_tickers=self.config.resolved_actual_etf_tickers(),
            etf_modes=self.config.resolved_etf_creation_modes(),
        )

    def build_signals(
        self,
        close_df: pd.DataFrame,
        yf_shares_df: pd.DataFrame,
        rule_6c11_df: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        empty_cols = [
            "Date",
            "ticker",
            "creation_redemption_mode",
            "est_flow",
            "est_flow_5d",
            "est_flow_z",
        ]
        if close_df is None or close_df.empty:
            self.last_etf_flows = {
                "cash": pd.DataFrame(columns=empty_cols),
                "non_cash": pd.DataFrame(columns=empty_cols),
            }
            return self.last_etf_flows

        shares_combined = (
            yf_shares_df.copy() if yf_shares_df is not None else pd.DataFrame(index=close_df.index)
        )
        if rule_6c11_df is not None and not rule_6c11_df.empty:
            aligned_6c11 = rule_6c11_df.reindex(close_df.index).ffill()
            for col in aligned_6c11.columns:
                shares_combined[col] = aligned_6c11[col].combine_first(
                    shares_combined.get(col, pd.Series(index=close_df.index, dtype=float))
                )

        if shares_combined.empty:
            self.last_etf_flows = {
                "cash": pd.DataFrame(columns=empty_cols),
                "non_cash": pd.DataFrame(columns=empty_cols),
            }
            return self.last_etf_flows

        modes = self.config.resolved_etf_creation_modes()
        cash_frames: List[pd.DataFrame] = []
        non_cash_frames: List[pd.DataFrame] = []

        for t in sorted(shares_combined.columns):
            if t not in close_df.columns:
                continue
            est_flow = signed_dollar_flow(shares_combined[t], close_df[t])
            if est_flow.dropna().empty:
                continue
            est_flow_5d = rolling_sum(est_flow, self.config.ret_window_days)
            est_flow_z = rolling_zscore(
                est_flow,
                window=self.config.z_window_daily,
                clip=self.config.z_clip,
                min_periods_floor=self.config.z_min_periods_floor,
                min_periods_divisor=self.config.z_min_periods_divisor,
            )
            mode = modes.get(t.upper(), "non_cash")
            t_df = pd.DataFrame(
                {
                    "Date": pd.to_datetime(close_df.index).strftime("%Y-%m-%d"),
                    "ticker": t.upper(),
                    "creation_redemption_mode": mode,
                    "est_flow": est_flow.values,
                    "est_flow_5d": est_flow_5d.values,
                    "est_flow_z": est_flow_z.values,
                }
            ).dropna(subset=["est_flow"], how="all")

            if t_df.empty:
                continue
            if mode == "cash":
                cash_frames.append(t_df)
            else:
                non_cash_frames.append(t_df)

        self.last_etf_flows = {
            "cash": (
                pd.concat(cash_frames, ignore_index=True).sort_values(["Date", "ticker"]).reset_index(drop=True)
                if cash_frames
                else pd.DataFrame(columns=empty_cols)
            ),
            "non_cash": (
                pd.concat(non_cash_frames, ignore_index=True).sort_values(["Date", "ticker"]).reset_index(drop=True)
                if non_cash_frames
                else pd.DataFrame(columns=empty_cols)
            ),
        }
        return self.last_etf_flows

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        cash_plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.etf_flow_cash_previous_output_path,
            date_col="Date",
        )
        non_cash_plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.etf_flow_non_cash_previous_output_path,
            date_col="Date",
        )
        print(f"[etf_flow_daily] Plans: cash={cash_plan.action} | non_cash={non_cash_plan.action}")
        needed = [p for p in (cash_plan, non_cash_plan) if p.action != "skip"]
        if save_outputs and not needed:
            return {"status": "skipped", "cash_plan": cash_plan, "non_cash_plan": non_cash_plan}

        fetch_start, fetch_end = compute_fetch_window(
            self.config.start_date,
            self.config.end_date,
            (cash_plan, non_cash_plan),
            warmup_days=self.config.warmup_days,
        )
        market = self.fetch_etf_prices_and_shares(fetch_start or self.config.start_date, fetch_end)
        rule_6c11_df = self.fetch_rule_6c11_disclosures()
        flows = self.build_signals(market["close"], market["shares"], rule_6c11_df)

        c_merged = pd.DataFrame()
        nc_merged = pd.DataFrame()
        if save_outputs:
            if cash_plan.action != "skip":
                cash_sliced = filter_long_df_by_date_col(
                    flows["cash"], cash_plan.fetch_start, cash_plan.fetch_end
                )
                c_merged = merge_and_write_long_csv(
                    cash_sliced,
                    self.config.etf_flow_cash_output_path,
                    existing_path=self.config.etf_flow_cash_previous_output_path,
                    date_col="Date",
                    key_cols=("Date", "ticker"),
                )
            elif (
                self.config.etf_flow_cash_previous_output_path
                and Path(self.config.etf_flow_cash_previous_output_path).is_file()
            ):
                c_merged = pd.read_csv(self.config.etf_flow_cash_previous_output_path)

            if non_cash_plan.action != "skip":
                non_cash_sliced = filter_long_df_by_date_col(
                    flows["non_cash"], non_cash_plan.fetch_start, non_cash_plan.fetch_end
                )
                nc_merged = merge_and_write_long_csv(
                    non_cash_sliced,
                    self.config.etf_flow_non_cash_output_path,
                    existing_path=self.config.etf_flow_non_cash_previous_output_path,
                    date_col="Date",
                    key_cols=("Date", "ticker"),
                )
            elif (
                self.config.etf_flow_non_cash_previous_output_path
                and Path(self.config.etf_flow_non_cash_previous_output_path).is_file()
            ):
                nc_merged = pd.read_csv(self.config.etf_flow_non_cash_previous_output_path)

            print(
                f"[etf_flow_daily] Saved cash={len(c_merged)} ({cash_plan.action}), "
                f"non_cash={len(nc_merged)} ({non_cash_plan.action})."
            )

        status = "incremental" if any(p.action == "incremental" for p in needed) else "fresh"
        return {
            "status": status,
            "cash_plan": cash_plan,
            "non_cash_plan": non_cash_plan,
            "etf_flow_cash_rows": len(c_merged),
            "etf_flow_non_cash_rows": len(nc_merged),
            "flows": flows,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ETFFlowDailyMonitor standalone or from pipeline JSON.")
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_etf_flow_daily_config

        cfg = to_etf_flow_daily_config(parse_pipeline_config(args.config).etf_flow_daily)
    else:
        cfg = ETFFlowDailyConfig()
    summary = ETFFlowDailyMonitor(cfg).run()
    print(f"[etf_flow_daily] status={summary.get('status')}")
