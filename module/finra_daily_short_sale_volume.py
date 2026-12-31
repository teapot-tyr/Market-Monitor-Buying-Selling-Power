from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_source_tool.finra_data_source import FINRADataSource, load_finra_source_config
from util.math_tools import rolling_zscore
from util.updating_utils import (
    align_blocks_to_index,
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
)
from data_source_tool.yfinance_data_source import ETFSpec, is_non_etf_market_symbol, load_etf_mapping


@dataclass
class FINRAShortVolumeConfig:
    """Configuration for finra_daily_short_sale_volume.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "finra_daily_short_sale_volume.csv")
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    finra_config_path: Optional[str] = "data_source_tool/finra_source_config.json"
    etf_mapping_path: Optional[str] = "data_source_tool/etf_mapping.json"
    etf_specs: Tuple[ETFSpec, ...] = ()

    def resolved_etf_specs(self) -> Tuple[ETFSpec, ...]:
        if self.etf_specs:
            return self.etf_specs
        if self.etf_mapping_path and Path(self.etf_mapping_path).is_file():
            return load_etf_mapping(self.etf_mapping_path)
        return ()

    def resolved_actual_etf_tickers(self) -> List[str]:
        return sorted(
            {
                spec.ticker
                for spec in self.resolved_etf_specs()
                if spec.ticker
                and spec.creation_redemption_mode != "index"
                and not is_non_etf_market_symbol(spec.ticker)
            }
        )

    def resolved_etf_groups(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for spec in self.resolved_etf_specs():
            if spec.creation_redemption_mode == "index" or is_non_etf_market_symbol(spec.ticker):
                continue
            existing = groups.setdefault(spec.asset_group, [])
            if spec.ticker not in existing:
                existing.append(spec.ticker)
        return groups


class FINRAShortVolumeMonitor:
    """Computes market-wide and per-ETF/group FINRA Reg SHO daily short-sale ratios & z-scores."""

    def __init__(self, config: FINRAShortVolumeConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def _get_finra_source(self) -> FINRADataSource:
        p = (
            self.config.finra_config_path
            if (self.config.finra_config_path and Path(self.config.finra_config_path).is_file())
            else None
        )
        return FINRADataSource(load_finra_source_config(p))

    def _zscore(self, series: pd.Series) -> pd.Series:
        return rolling_zscore(
            series,
            window=self.config.z_window_daily,
            clip=self.config.z_clip,
            min_periods_floor=self.config.z_min_periods_floor,
            min_periods_divisor=self.config.z_min_periods_divisor,
        )

    def build_signals(self, trading_dates: pd.DatetimeIndex) -> pd.DataFrame:
        if trading_dates.empty:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df

        all_tickers = self.config.resolved_actual_etf_tickers()
        mkt_df, ticker_map = self._get_finra_source().fetch_short_volume_raw(
            trading_dates=trading_dates,
            target_tickers=all_tickers,
        )
        if mkt_df.empty and not ticker_map:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df

        if not mkt_df.empty:
            own_idx = pd.to_datetime(mkt_df.index).tz_localize(None).normalize().sort_values().unique()
        else:
            all_t_idx = [
                pd.to_datetime(tdf.index).tz_localize(None).normalize()
                for tdf in ticker_map.values()
                if not tdf.empty
            ]
            own_idx = (
                pd.DatetimeIndex(sorted(set().union(*all_t_idx)), name="Date")
                if all_t_idx
                else pd.DatetimeIndex([], name="Date")
            )

        out = mkt_df.copy() if not mkt_df.empty else pd.DataFrame(index=own_idx)
        for sym, tdf in ticker_map.items():
            if tdf.empty or "ratio" not in tdf.columns:
                continue
            out[f"{sym.lower()}_ratio"] = pd.to_numeric(tdf["ratio"], errors="coerce")

        if "mkt_ratio" in out.columns:
            out["mkt_ratio_z"] = self._zscore(out["mkt_ratio"])

        for group_name, group_tickers in self.config.resolved_etf_groups().items():
            if not group_tickers:
                continue
            short_parts: List[pd.Series] = []
            tot_parts: List[pd.Series] = []
            ratio_parts: List[pd.Series] = []
            for sym in group_tickers:
                tdf = ticker_map.get(sym.upper(), pd.DataFrame())
                if tdf.empty:
                    continue
                if {"short_vol", "total_vol"}.issubset(tdf.columns):
                    sv = pd.to_numeric(tdf["short_vol"], errors="coerce")
                    tv = pd.to_numeric(tdf["total_vol"], errors="coerce")
                    valid_vol = sv.notna() & tv.notna() & (tv > 0)
                    if valid_vol.any():
                        short_parts.append(sv.where(valid_vol, 0.0))
                        tot_parts.append(tv.where(valid_vol, 0.0))
                if "ratio" in tdf.columns:
                    ratio_parts.append(pd.to_numeric(tdf["ratio"], errors="coerce"))

            ratio_col = f"{group_name}_etf_ratio"
            if short_parts and tot_parts:
                s_sum = pd.concat(short_parts, axis=1).sum(axis=1, min_count=1)
                t_sum = pd.concat(tot_parts, axis=1).sum(axis=1, min_count=1).replace(0, np.nan)
                out[ratio_col] = s_sum / t_sum
            elif ratio_parts:
                out[ratio_col] = pd.concat(ratio_parts, axis=1).mean(axis=1)
            else:
                out[ratio_col] = np.nan

            out[f"{ratio_col}_z"] = self._zscore(out[ratio_col])

        renamed = out.rename(columns={c: f"finra_short_{c}" for c in out.columns})
        self.last_df = align_blocks_to_index([(renamed, "", True)], own_idx)
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[finra_daily_short_sale_volume] Plan={plan.action} | {plan.reason}")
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
        eff_end = fetch_end or effective_end_date(self.config.end_date)
        trading_dates = pd.bdate_range(eff_start, eff_end)
        df = self.build_signals(trading_dates)
        saved = (
            save_or_load_date_csv(
                df, plan, self.config.output_path, self.config.previous_output_path
            )
            if save_outputs
            else df
        )
        print(
            f"[finra_daily_short_sale_volume] Saved {len(saved)} rows ({plan.action}) -> "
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
        description="Run FINRAShortVolumeMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_finra_short_volume_config

        cfg = to_finra_short_volume_config(
            parse_pipeline_config(args.config).finra_daily_short_sale_volume
        )
    else:
        cfg = FINRAShortVolumeConfig()
    summary = FINRAShortVolumeMonitor(cfg).run()
    print(
        f"[finra_daily_short_sale_volume] status={summary.get('status')}, "
        f"rows={summary.get('rows', 0)}"
    )
