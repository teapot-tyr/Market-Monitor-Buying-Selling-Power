from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data_source_tool.ici_data_source import ICIDataSource, load_ici_source_config
from util.math_tools import rolling_zscore, safe_ratio
from util.updating_utils import (
    align_blocks_to_index,
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
)


@dataclass
class ICIFundFlowsConfig:
    """Configuration for ici_fund_flows.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "ici_fund_flows.csv")
    warmup_days: int = 400
    z_window_slow: int = 12
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ici_ma_window: int = 4
    ici_ma_min_periods: int = 2
    ici_config_path: Optional[str] = "data_source_tool/ici_source_config.json"


class ICIFundFlowsMonitor:
    """Pulls ICI mutual fund, ETF, and MMF releases and computes weekly-normalized flows & z-scores."""

    def __init__(self, config: ICIFundFlowsConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def _get_ici_source(self) -> ICIDataSource:
        p = (
            self.config.ici_config_path
            if (self.config.ici_config_path and Path(self.config.ici_config_path).is_file())
            else None
        )
        return ICIDataSource(load_ici_source_config(p))

    def _zscore(self, series: pd.Series) -> pd.Series:
        return rolling_zscore(
            series,
            window=self.config.z_window_slow,
            clip=self.config.z_clip,
            min_periods_floor=self.config.z_min_periods_floor,
            min_periods_divisor=self.config.z_min_periods_divisor,
        )

    def build_signals(self, start_date: str, end_date: str) -> pd.DataFrame:
        raw_map = self._get_ici_source().fetch_datasets_raw(
            start_date=start_date,
            end_date=end_date,
        )
        if not raw_map:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df

        processed: List[pd.DataFrame] = []
        for dataset_key, df_in in raw_map.items():
            if df_in is None or df_in.empty:
                continue
            merged = df_in.copy()
            if dataset_key in ("ici_mf_flows", "ici_etf_flows"):
                freq_col = f"{dataset_key}_freq_weeks"
                freq_weeks = merged[freq_col].replace(0, np.nan)
                flow_cols = [
                    c
                    for c in merged.columns
                    if c.startswith(f"{dataset_key}_")
                    and not c.endswith(("_is_weekly", "_freq_weeks"))
                ]
                norm_extras: Dict[str, pd.Series] = {}
                for col in flow_cols:
                    wk_norm = merged[col] / freq_weeks
                    norm_extras[f"{col}_wk_norm"] = wk_norm
                    norm_extras[f"{col}_wk_norm_ma4"] = wk_norm.rolling(
                        self.config.ici_ma_window,
                        min_periods=self.config.ici_ma_min_periods,
                    ).mean()
                    norm_extras[f"{col}_wk_norm_z"] = self._zscore(wk_norm)
                merged = pd.concat([merged, pd.DataFrame(norm_extras, index=merged.index)], axis=1)

            if dataset_key == "ici_mm_summary":
                for grp in ["all", "inst", "retail"]:
                    tna_col = f"ici_mm_summary_{grp}_total_tna"
                    if tna_col in merged.columns:
                        merged[f"ici_mm_summary_{grp}_flow_1w"] = merged[tna_col].diff()
                if "ici_mm_summary_all_flow_1w" in merged.columns:
                    merged["ici_mm_summary_all_flow_z"] = self._zscore(
                        merged["ici_mm_summary_all_flow_1w"]
                    )
                if {"ici_mm_summary_retail_total_tna", "ici_mm_summary_all_total_tna"}.issubset(
                    merged.columns
                ):
                    merged["ici_mm_summary_retail_share"] = safe_ratio(
                        merged["ici_mm_summary_retail_total_tna"],
                        merged["ici_mm_summary_all_total_tna"],
                    )
            processed.append(merged)

        if not processed:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df
        combined = pd.concat(processed, axis=1).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        ici_idx = pd.to_datetime(combined.index).tz_localize(None).normalize().sort_values().unique()
        self.last_df = align_blocks_to_index([(combined, "ici", False)], ici_idx)
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[ici_fund_flows] Plan={plan.action} | {plan.reason}")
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
        print(f"[ici_fund_flows] Saved {len(saved)} rows ({plan.action}) -> {self.config.output_path}")
        return {
            "status": plan.action,
            "plan": plan,
            "rows": len(saved),
            "output_path": self.config.output_path,
            "df": saved,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ICIFundFlowsMonitor standalone or from pipeline JSON.")
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_ici_fund_flows_config

        cfg = to_ici_fund_flows_config(parse_pipeline_config(args.config).ici_fund_flows)
    else:
        cfg = ICIFundFlowsConfig()
    summary = ICIFundFlowsMonitor(cfg).run()
    print(f"[ici_fund_flows] status={summary.get('status')}, rows={summary.get('rows', 0)}")
