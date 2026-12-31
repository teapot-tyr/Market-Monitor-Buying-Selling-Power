from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from data_source_tool.finra_data_source import FINRADataSource, load_finra_source_config
from util.math_tools import pct_return, safe_ratio
from util.updating_utils import (
    align_blocks_to_index,
    plan_output,
    save_or_load_date_csv,
)


@dataclass
class FINRAMarginConfig:
    """Configuration for finra_monthly_margin_and_cash.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "finra_monthly_margin_and_cash.csv")
    finra_config_path: Optional[str] = "data_source_tool/finra_source_config.json"


class FINRAMarginMonitor:
    """Fetches and derives FINRA monthly margin debt and cash/margin free-credit account stats."""

    def __init__(self, config: FINRAMarginConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def _get_finra_source(self) -> FINRADataSource:
        p = (
            self.config.finra_config_path
            if (self.config.finra_config_path and Path(self.config.finra_config_path).is_file())
            else None
        )
        return FINRADataSource(load_finra_source_config(p))

    def build_signals(self) -> pd.DataFrame:
        raw_df = self._get_finra_source().fetch_margin_raw()
        if raw_df is None or raw_df.empty:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df

        df = raw_df.copy()
        if {"free_credit_cash", "free_credit_margin"}.issubset(df.columns):
            df["total_free_credit"] = df["free_credit_cash"] + df["free_credit_margin"]
        if {"margin_debit", "total_free_credit"}.issubset(df.columns):
            df["net_credit"] = df["total_free_credit"] - df["margin_debit"]
            df["margin_to_free_credit"] = safe_ratio(df["margin_debit"], df["total_free_credit"])
            df["margin_debit_mom"] = pct_return(df["margin_debit"], 1)
            df["free_credit_mom"] = pct_return(df["total_free_credit"], 1)

        fm_idx = pd.to_datetime(df.index).tz_localize(None).normalize().sort_values().unique()
        self.last_df = align_blocks_to_index([(df, "finra", False)], fm_idx)
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[finra_monthly_margin_and_cash] Plan={plan.action} | {plan.reason}")
        if save_outputs and plan.action == "skip":
            return {"status": "skipped", "plan": plan}

        df = self.build_signals()
        saved = (
            save_or_load_date_csv(
                df, plan, self.config.output_path, self.config.previous_output_path
            )
            if save_outputs
            else df
        )
        print(
            f"[finra_monthly_margin_and_cash] Saved {len(saved)} rows ({plan.action}) -> "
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
        description="Run FINRAMarginMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_finra_margin_config

        cfg = to_finra_margin_config(parse_pipeline_config(args.config).finra_monthly_margin_and_cash)
    else:
        cfg = FINRAMarginConfig()
    summary = FINRAMarginMonitor(cfg).run()
    print(f"[finra_monthly_margin_and_cash] status={summary.get('status')}, rows={summary.get('rows', 0)}")
