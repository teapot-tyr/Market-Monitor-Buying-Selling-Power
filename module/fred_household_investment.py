from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from data_source_tool.fed_data_source import FedDataSource, load_fed_source_config
from util.math_tools import (
    align_to_business_days,
    batch_safe_ratios,
    implied_revaluation,
    tx_pct_of_prior_level,
)
from util.updating_utils import (
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
    slice_fred_group,
)


@dataclass
class FREDHouseholdInvestmentConfig:
    """Configuration for fred_household_investment.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "fred_household_investment.csv")
    warmup_days: int = 400
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


class FREDHouseholdInvestmentMonitor:
    """Builds quarterly Z.1 Households & Nonprofits balance sheet, equities, cash & allocation table."""

    RAW_ALIASES = frozenset(
        {
            "hh_net_worth",
            "hh_real_estate",
            "z1_hh_equities_all",
            "z1_hh_equities_all_tx",
            "z1_hh_deposits_and_mmf",
            "z1_hh_deposits_mmf_tx",
            "z1_hh_mmf",
            "z1_hh_fin_assets",
        }
    )

    OUTPUT_COLS = frozenset(
        {
            *RAW_ALIASES,
            "hh_eq_reval_implied",
            "hh_eq_tx_pct_level",
            "hh_liquidity_ratio_fin",
            "hh_mmf_share_of_cash",
            "hh_cash_to_equities",
            "hh_equity_share_fin",
        }
    )

    def __init__(self, config: FREDHouseholdInvestmentConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def _get_fed_source(self) -> FedDataSource:
        p = (
            self.config.fed_config_path
            if (self.config.fed_config_path and Path(self.config.fed_config_path).is_file())
            else None
        )
        return FedDataSource(load_fed_source_config(p))

    def build_signals(self, start_date: str, end_date: str) -> pd.DataFrame:
        fed_src = self._get_fed_source()
        subset_map = {
            k: v for k, v in fed_src.config.fred_series.items() if k in self.RAW_ALIASES
        }
        if not subset_map:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df
        raw_df = fed_src.fetch_fred_series_raw(
            start_date=start_date,
            end_date=end_date,
            series_map=subset_map,
        )
        if raw_df is None or raw_df.empty:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df

        df = raw_df.copy().sort_index()
        if {"z1_hh_equities_all", "z1_hh_equities_all_tx"}.issubset(df.columns):
            reval = implied_revaluation(df["z1_hh_equities_all"], df["z1_hh_equities_all_tx"])
            tx_pct = tx_pct_of_prior_level(df["z1_hh_equities_all"], df["z1_hh_equities_all_tx"])
            if not reval.dropna().empty:
                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            {"hh_eq_reval_implied": reval, "hh_eq_tx_pct_level": tx_pct},
                            index=df.index,
                        ),
                    ],
                    axis=1,
                )

        aligned = align_to_business_days(df)
        ratios = batch_safe_ratios(
            aligned,
            (
                ("z1_hh_deposits_and_mmf", "z1_hh_fin_assets", "hh_liquidity_ratio_fin"),
                ("z1_hh_mmf", "z1_hh_deposits_and_mmf", "hh_mmf_share_of_cash"),
                ("z1_hh_deposits_and_mmf", "z1_hh_equities_all", "hh_cash_to_equities"),
                ("z1_hh_equities_all", "z1_hh_fin_assets", "hh_equity_share_fin"),
            ),
        )
        if not ratios.empty:
            aligned = pd.concat([aligned, ratios], axis=1)
        self.last_df = slice_fred_group(aligned, self.OUTPUT_COLS, prefix="fred")
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[fred_household_investment] Plan={plan.action} | {plan.reason}")
        if save_outputs and plan.action == "skip":
            return {"status": "skipped", "plan": plan}

        fetch_start, fetch_end = compute_fetch_window(
            self.config.start_date,
            self.config.end_date,
            [plan],
            warmup_days=self.config.warmup_days,
        )
        eff_start = (
            pd.Timestamp(fetch_start or self.config.start_date)
            - pd.Timedelta(days=max(0, self.config.warmup_days))
        ).strftime("%Y-%m-%d")
        df = self.build_signals(eff_start, fetch_end or effective_end_date(self.config.end_date))
        saved = (
            save_or_load_date_csv(
                df, plan, self.config.output_path, self.config.previous_output_path
            )
            if save_outputs
            else df
        )
        print(
            f"[fred_household_investment] Saved {len(saved)} rows ({plan.action}) -> "
            f"{self.config.output_path}"
        )
        return {
            "status": plan.action,
            "plan": plan,
            "rows": len(saved),
            "output_path": self.config.output_path,
            "df": saved,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run FREDHouseholdInvestmentMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_fred_household_investment_config

        cfg = to_fred_household_investment_config(
            parse_pipeline_config(args.config).fred_household_investment
        )
    else:
        cfg = FREDHouseholdInvestmentConfig()
    summary = FREDHouseholdInvestmentMonitor(cfg).run()
    print(f"[fred_household_investment] status={summary.get('status')}, rows={summary.get('rows', 0)}")
