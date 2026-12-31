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
    native_diff,
    native_pct_change,
    rolling_zscore,
)
from util.updating_utils import (
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
    slice_fred_group,
)


@dataclass
class FREDHouseholdLiquidityConfig:
    """Configuration for fred_household_liquidity_leverage.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "fred_household_liquidity_leverage.csv")
    warmup_days: int = 400
    z_window_slow: int = 12
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    fred_slow_diff_periods: int = 4
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


class FREDHouseholdLiquidityMonitor:
    """Builds household retail MMF, DABSHNO cash, consumer credit, mortgages, DSR & delinquency table."""

    RAW_ALIASES = frozenset(
        {
            "wrmfns",
            "totalsl",
            "g19_revolving_credit",
            "g19_nonrevolving_credit",
            "psavert",
            "mortgage30us",
            "hh_mortgages",
            "hh_total_liabilities",
            "hh_tdsp",
            "hh_mdsp",
            "hh_cdsp",
            "dr_credit_card",
            "dr_mortgage",
            "dr_consumer_loans",
            "z1_hh_deposits_and_mmf",
            "hh_net_worth",
            "z1_hh_fin_assets",
        }
    )

    OUTPUT_COLS = frozenset(
        {
            "wrmfns",
            "wrmfns_flow_1w",
            "wrmfns_flow_4w",
            "wrmfns_flow_z",
            "totalsl",
            "g19_revolving_credit",
            "g19_revolving_mom",
            "g19_nonrevolving_credit",
            "g19_nonrevolving_mom",
            "psavert",
            "mortgage30us",
            "hh_mortgages",
            "hh_mortgages_qoq",
            "hh_total_liabilities",
            "hh_liabilities_qoq",
            "hh_mortgage_share_of_debt",
            "hh_debt_to_net_worth",
            "hh_debt_to_fin_assets",
            "z1_hh_deposits_and_mmf",
            "hh_cash_to_revolving_credit",
            "hh_cash_to_consumer_credit",
            "hh_cash_to_total_debt",
            "hh_tdsp",
            "hh_mdsp",
            "hh_cdsp",
            "dr_credit_card",
            "dr_mortgage",
            "dr_consumer_loans",
        }
    )

    def __init__(self, config: FREDHouseholdLiquidityConfig):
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
        native_extra: Dict[str, pd.Series] = {}
        if "wrmfns" in df.columns:
            flow_1w = native_diff(df["wrmfns"], 1)
            flow_4w = native_diff(df["wrmfns"], self.config.fred_slow_diff_periods)
            if not flow_1w.dropna().empty:
                native_extra["wrmfns_flow_1w"] = flow_1w
                native_extra["wrmfns_flow_4w"] = flow_4w
                native_extra["wrmfns_flow_z"] = rolling_zscore(
                    flow_1w,
                    window=self.config.z_window_slow,
                    clip=self.config.z_clip,
                    min_periods_floor=self.config.z_min_periods_floor,
                    min_periods_divisor=self.config.z_min_periods_divisor,
                )
        pct_map = {
            "g19_revolving_credit": "g19_revolving_mom",
            "g19_nonrevolving_credit": "g19_nonrevolving_mom",
            "hh_mortgages": "hh_mortgages_qoq",
            "hh_total_liabilities": "hh_liabilities_qoq",
        }
        for alias, out_col in pct_map.items():
            if alias in df.columns:
                pct = native_pct_change(df[alias], 1)
                if not pct.dropna().empty:
                    native_extra[out_col] = pct
        if native_extra:
            df = pd.concat([df, pd.DataFrame(native_extra, index=df.index)], axis=1)

        aligned = align_to_business_days(df)
        ratios = batch_safe_ratios(
            aligned,
            (
                ("hh_mortgages", "hh_total_liabilities", "hh_mortgage_share_of_debt"),
                ("hh_total_liabilities", "hh_net_worth", "hh_debt_to_net_worth"),
                ("hh_total_liabilities", "z1_hh_fin_assets", "hh_debt_to_fin_assets"),
                ("z1_hh_deposits_and_mmf", "g19_revolving_credit", "hh_cash_to_revolving_credit"),
                ("z1_hh_deposits_and_mmf", "totalsl", "hh_cash_to_consumer_credit"),
                ("z1_hh_deposits_and_mmf", "hh_total_liabilities", "hh_cash_to_total_debt"),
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
        print(f"[fred_household_liquidity_leverage] Plan={plan.action} | {plan.reason}")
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
            f"[fred_household_liquidity_leverage] Saved {len(saved)} rows ({plan.action}) -> "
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
        description="Run FREDHouseholdLiquidityMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_fred_household_liquidity_config

        cfg = to_fred_household_liquidity_config(
            parse_pipeline_config(args.config).fred_household_liquidity_leverage
        )
    else:
        cfg = FREDHouseholdLiquidityConfig()
    summary = FREDHouseholdLiquidityMonitor(cfg).run()
    print(
        f"[fred_household_liquidity_leverage] status={summary.get('status')}, "
        f"rows={summary.get('rows', 0)}"
    )
