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
)
from util.updating_utils import (
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
    slice_fred_group,
)


@dataclass
class FREDFedBankingConfig:
    """Configuration for fred_fed_banking_money_supply.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "fred_fed_banking_money_supply.csv")
    warmup_days: int = 400
    fred_slow_diff_periods: int = 4
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"


class FREDFedBankingMonitor:
    """Builds Fed H.4.1 balance sheet, H.8 weekly/monthly commercial banking, SLOOS, and M2SL table."""

    RAW_ALIASES = frozenset(
        {
            "walcl",
            "wtregen",
            "h41_treasuries",
            "h41_mbs",
            "h41_reserves",
            "h41_repos",
            "h41_primary_credit",
            "m2sl",
            "h8_bank_deposits",
            "h8_bank_credit",
            "h8_bank_cash_assets_w",
            "h8_loans_leases_w",
            "h8_securities_w",
            "h8_ci_loans_w",
            "h8_real_estate_loans_w",
            "h8_consumer_loans_w",
            "h8_bank_deposits_m",
            "h8_bank_credit_m",
            "h8_bank_cash_assets_m",
            "h8_loans_leases_m",
            "h8_securities_m",
            "h8_ci_loans_m",
            "h8_real_estate_loans_m",
            "h8_consumer_loans_m",
            "sloos_willingness_consumer",
            "sloos_tighten_ci_large",
            "sloos_tighten_ci_small",
            "sloos_tighten_credit_card",
            "sloos_demand_ci_large",
            "sloos_spreads_ci_large",
            "sloos_tighten_cre_nonfarm",
            "sloos_tighten_cre_construction",
            "sloos_tighten_mortgage_gse",
        }
    )

    OUTPUT_COLS = frozenset(
        {
            *RAW_ALIASES,
            "walcl_chg_1w",
            "walcl_chg_4w",
            "wtregen_chg_1w",
            "wtregen_chg_4w",
            "h41_treasuries_chg_1w",
            "h41_treasuries_chg_4w",
            "h41_treasuries_share_assets",
            "h41_mbs_chg_1w",
            "h41_mbs_chg_4w",
            "h41_mbs_share_assets",
            "h41_reserves_chg_1w",
            "h41_reserves_chg_4w",
            "h41_reserves_share_assets",
            "h8_bank_deposits_chg_1w",
            "h8_bank_deposits_chg_4w",
            "h8_bank_credit_chg_1w",
            "h8_bank_credit_chg_4w",
            "h8_bank_cash_assets_w_chg_1w",
            "h8_bank_cash_assets_w_chg_4w",
            "h8_loans_leases_w_chg_1w",
            "h8_loans_leases_w_chg_4w",
            "h8_securities_w_chg_1w",
            "h8_securities_w_chg_4w",
            "h8_ci_loans_w_chg_1w",
            "h8_ci_loans_w_chg_4w",
            "h8_real_estate_loans_w_chg_1w",
            "h8_real_estate_loans_w_chg_4w",
            "h8_consumer_loans_w_chg_1w",
            "h8_consumer_loans_w_chg_4w",
            "h8_bank_deposits_m_mom",
            "h8_bank_credit_m_mom",
            "h8_bank_cash_assets_m_mom",
            "h8_loans_leases_m_mom",
            "h8_securities_m_mom",
            "h8_ci_loans_m_mom",
            "h8_real_estate_loans_m_mom",
            "h8_consumer_loans_m_mom",
            "bank_loan_to_deposit_w",
            "bank_cash_to_deposits_w",
            "bank_securities_share_credit_w",
            "bank_loan_to_deposit_m",
            "bank_cash_to_deposits_m",
            "bank_securities_share_credit_m",
        }
    )

    def __init__(self, config: FREDFedBankingConfig):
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
        weekly_aliases = (
            "walcl",
            "wtregen",
            "h41_treasuries",
            "h41_mbs",
            "h41_reserves",
            "h8_bank_deposits",
            "h8_bank_credit",
            "h8_bank_cash_assets_w",
            "h8_loans_leases_w",
            "h8_securities_w",
            "h8_ci_loans_w",
            "h8_real_estate_loans_w",
            "h8_consumer_loans_w",
        )
        for alias in weekly_aliases:
            if alias in df.columns:
                d1 = native_diff(df[alias], 1)
                d_slow = native_diff(df[alias], self.config.fred_slow_diff_periods)
                if not d1.dropna().empty:
                    native_extra[f"{alias}_chg_1w"] = d1
                    native_extra[f"{alias}_chg_4w"] = d_slow
        monthly_aliases = (
            "h8_bank_deposits_m",
            "h8_bank_credit_m",
            "h8_bank_cash_assets_m",
            "h8_loans_leases_m",
            "h8_securities_m",
            "h8_ci_loans_m",
            "h8_real_estate_loans_m",
            "h8_consumer_loans_m",
        )
        for alias in monthly_aliases:
            if alias in df.columns:
                mom = native_pct_change(df[alias], 1)
                if not mom.dropna().empty:
                    native_extra[f"{alias}_mom"] = mom
        if native_extra:
            df = pd.concat([df, pd.DataFrame(native_extra, index=df.index)], axis=1)

        aligned = align_to_business_days(df)
        ratios = batch_safe_ratios(
            aligned,
            (
                ("h41_treasuries", "walcl", "h41_treasuries_share_assets"),
                ("h41_mbs", "walcl", "h41_mbs_share_assets"),
                ("h41_reserves", "walcl", "h41_reserves_share_assets"),
                ("h8_loans_leases_w", "h8_bank_deposits", "bank_loan_to_deposit_w"),
                ("h8_bank_cash_assets_w", "h8_bank_deposits", "bank_cash_to_deposits_w"),
                ("h8_securities_w", "h8_bank_credit", "bank_securities_share_credit_w"),
                ("h8_loans_leases_m", "h8_bank_deposits_m", "bank_loan_to_deposit_m"),
                ("h8_bank_cash_assets_m", "h8_bank_deposits_m", "bank_cash_to_deposits_m"),
                ("h8_securities_m", "h8_bank_credit_m", "bank_securities_share_credit_m"),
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
        print(f"[fred_fed_banking_money_supply] Plan={plan.action} | {plan.reason}")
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
            f"[fred_fed_banking_money_supply] Saved {len(saved)} rows ({plan.action}) -> "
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
        description="Run FREDFedBankingMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_fred_fed_banking_config

        cfg = to_fred_fed_banking_config(
            parse_pipeline_config(args.config).fred_fed_banking_money_supply
        )
    else:
        cfg = FREDFedBankingConfig()
    summary = FREDFedBankingMonitor(cfg).run()
    print(f"[fred_fed_banking_money_supply] status={summary.get('status')}, rows={summary.get('rows', 0)}")
