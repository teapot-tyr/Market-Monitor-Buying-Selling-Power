from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from util.math_tools import (
    dollar_volume,
    pct_return,
    realized_volatility,
    rolling_sum,
    rolling_zscore,
    safe_ratio,
)
from util.updating_utils import (
    compute_fetch_window,
    filter_long_df_by_date_col,
    merge_and_write_long_csv,
    plan_output,
    save_or_load_date_csv,
)
from data_source_tool.yfinance_data_source import (
    ETFSpec,
    YFinanceDataSource,
    is_non_etf_market_symbol,
    load_etf_mapping,
    load_yfinance_source_config,
)


@dataclass
class ETFMarketDailyConfig:
    """Configuration for etf_market_daily_monitor.csv and etf_market_aggregates_and_spreads.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    etf_market_previous_output_path: Optional[str] = None
    etf_market_output_path: str = str(Path("outputs") / "etf_market_daily_monitor.csv")
    etf_aggregates_previous_output_path: Optional[str] = None
    etf_aggregates_output_path: str = str(
        Path("outputs") / "etf_market_aggregates_and_spreads.csv"
    )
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

    def resolved_etf_specs(self) -> Tuple[ETFSpec, ...]:
        if self.etf_specs:
            return self.etf_specs
        if self.etf_mapping_path and Path(self.etf_mapping_path).is_file():
            return load_etf_mapping(self.etf_mapping_path)
        return ()

    def resolved_etf_creation_modes(self) -> Dict[str, str]:
        return {spec.ticker: spec.creation_redemption_mode for spec in self.resolved_etf_specs()}

    def resolved_index_tickers(self) -> set[str]:
        return {
            spec.ticker
            for spec in self.resolved_etf_specs()
            if spec.creation_redemption_mode == "index" or is_non_etf_market_symbol(spec.ticker)
        }

    def resolved_etf_download_tickers(self) -> List[str]:
        return sorted(
            {str(spec.ticker).strip().upper() for spec in self.resolved_etf_specs() if str(spec.ticker).strip()}
        )

    def resolved_etf_groups(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for spec in self.resolved_etf_specs():
            cleaned = str(spec.ticker).strip().upper()
            if not cleaned:
                continue
            existing = groups.setdefault(spec.asset_group, [])
            if cleaned not in existing:
                existing.append(cleaned)
        return groups

    def resolved_leveraged_pairs(self) -> List[Tuple[List[str], List[str], str]]:
        groups = self.resolved_etf_groups()
        pairs: List[Tuple[List[str], List[str], str]] = []
        for group_name, bulls in groups.items():
            if not group_name.endswith("_bull"):
                continue
            prefix = group_name[: -len("_bull")]
            bears = groups.get(f"{prefix}_bear", [])
            if bulls and bears:
                pairs.append((bulls, bears, prefix))
        return pairs


class ETFMarketDailyMonitor:
    """Computes daily per-ETF market metrics, asset-type returns, dollar volumes, spreads, and ^VIX term structure."""

    def __init__(self, config: ETFMarketDailyConfig):
        self.config = config
        self.last_etf_market_df: pd.DataFrame = pd.DataFrame()
        self.last_etf_aggregates_df: pd.DataFrame = pd.DataFrame()

    def _get_yf_source(self) -> YFinanceDataSource:
        p = (
            self.config.yfinance_config_path
            if (self.config.yfinance_config_path and Path(self.config.yfinance_config_path).is_file())
            else None
        )
        return YFinanceDataSource(load_yfinance_source_config(p))

    def _zscore(self, series: pd.Series) -> pd.Series:
        return rolling_zscore(
            series,
            window=self.config.z_window_daily,
            clip=self.config.z_clip,
            min_periods_floor=self.config.z_min_periods_floor,
            min_periods_divisor=self.config.z_min_periods_divisor,
        )

    def fetch_etf_prices(self, start_date: str, end_date: str) -> Dict[str, Any]:
        return self._get_yf_source().download_price_and_volume(
            tickers=self.config.resolved_etf_download_tickers(),
            start_date=start_date,
            end_date=end_date,
            auto_adjust=True,
            etf_modes=self.config.resolved_etf_creation_modes(),
        )

    def build_signals(self, close_df: pd.DataFrame, volume_df: pd.DataFrame) -> pd.DataFrame:
        market_cols = [
            "date",
            "etf_ticker",
            "close",
            "ret_1d",
            "ret_5d",
            "rvol_20d",
            "dvol",
            "dvol_5d",
            "dvol_z",
        ]
        if close_df is None or close_df.empty:
            self.last_etf_market_df = pd.DataFrame(columns=market_cols)
            self.last_etf_aggregates_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_etf_aggregates_df

        ret_w = self.config.ret_window_days
        all_tickers = [t for t in self.config.resolved_etf_download_tickers() if t in close_df.columns]
        if not all_tickers:
            all_tickers = list(close_df.columns)

        date_strs = pd.to_datetime(close_df.index).strftime("%Y-%m-%d")
        long_frames: List[pd.DataFrame] = []
        dvol_map: Dict[str, pd.Series] = {}
        ret1_map: Dict[str, pd.Series] = {}
        retw_map: Dict[str, pd.Series] = {}

        for t in all_tickers:
            px = pd.to_numeric(close_df[t], errors="coerce")
            r1 = pct_return(px, 1)
            r5 = pct_return(px, ret_w)
            ret1_map[t] = r1
            retw_map[t] = r5
            rv = realized_volatility(
                r1,
                window=self.config.rvol_window_days,
                min_periods=self.config.rvol_min_periods,
                trading_days_per_year=self.config.trading_days_per_year,
            )
            if volume_df is not None and not volume_df.empty and t in volume_df.columns:
                dv = dollar_volume(px, volume_df[t])
                dvol_map[t] = dv
                dv5 = rolling_sum(dv, ret_w)
                dvz = self._zscore(dv)
            else:
                dv = pd.Series(np.nan, index=close_df.index)
                dv5 = pd.Series(np.nan, index=close_df.index)
                dvz = pd.Series(np.nan, index=close_df.index)

            long_frames.append(
                pd.DataFrame(
                    {
                        "date": date_strs,
                        "etf_ticker": t,
                        "close": px.values,
                        "ret_1d": r1.values,
                        "ret_5d": r5.values,
                        "rvol_20d": rv.values,
                        "dvol": dv.values,
                        "dvol_5d": dv5.values,
                        "dvol_z": dvz.values,
                    }
                )
            )

        if long_frames:
            self.last_etf_market_df = (
                pd.concat(long_frames, ignore_index=True)
                .dropna(subset=["close"])
                .sort_values(["date", "etf_ticker"])
                .reset_index(drop=True)
            )
        else:
            self.last_etf_market_df = pd.DataFrame(columns=market_cols)

        agg_cols: Dict[str, pd.Series] = {}
        groups = self.config.resolved_etf_groups()
        group_ret1_map: Dict[str, pd.Series] = {}
        group_retw_map: Dict[str, pd.Series] = {}

        for group_name, group_tickers in groups.items():
            r1_cols = [ret1_map[t] for t in group_tickers if t in ret1_map]
            rw_cols = [retw_map[t] for t in group_tickers if t in retw_map]
            if r1_cols:
                avg_1d = pd.concat(r1_cols, axis=1).mean(axis=1)
                group_ret1_map[group_name] = avg_1d
                agg_cols[f"etf_{group_name}_ret_1d"] = avg_1d
            if rw_cols:
                avg_w = pd.concat(rw_cols, axis=1).mean(axis=1)
                group_retw_map[group_name] = avg_w
                agg_cols[f"etf_{group_name}_ret_5d"] = avg_w

        def _pick_group(g_map: Dict[str, pd.Series], *candidates: str) -> Optional[pd.Series]:
            for name in candidates:
                if name in g_map:
                    return g_map[name]
            return None

        spread_specs = (
            ("equity_vs_hy", ("equity",), ("credit_hy", "hy")),
            ("hy_vs_ig", ("credit_hy", "hy"), ("credit_ig", "ig")),
            ("ig_vs_rates", ("credit_ig", "ig"), ("rates",)),
            ("cyc_vs_def", ("equity_cyclical",), ("equity_defensive",)),
        )
        for label, long_names, short_names in spread_specs:
            l_1d = _pick_group(group_ret1_map, *long_names)
            s_1d = _pick_group(group_ret1_map, *short_names)
            if l_1d is not None and s_1d is not None:
                agg_cols[f"etf_{label}_ret_1d"] = l_1d - s_1d
            l_5d = _pick_group(group_retw_map, *long_names)
            s_5d = _pick_group(group_retw_map, *short_names)
            if l_5d is not None and s_5d is not None:
                agg_cols[f"etf_{label}_ret_5d"] = l_5d - s_5d

        index_tickers = self.config.resolved_index_tickers()
        if dvol_map:
            def _group_dvol(tickers: List[str]) -> Optional[pd.Series]:
                cols = [
                    dvol_map[t]
                    for t in tickers
                    if t in dvol_map and t not in index_tickers and not is_non_etf_market_symbol(t)
                ]
                if not cols:
                    return None
                return pd.concat(cols, axis=1).sum(axis=1, min_count=1)

            all_dvol = _group_dvol(all_tickers)
            if all_dvol is not None:
                agg_cols["etf_all_dvol"] = all_dvol
                agg_cols["etf_all_dvol_z"] = self._zscore(all_dvol)

            for group_name, group_tickers in groups.items():
                g_dvol = _group_dvol(group_tickers)
                if g_dvol is not None:
                    agg_cols[f"etf_{group_name}_dvol"] = g_dvol
                    agg_cols[f"etf_{group_name}_dvol_z"] = self._zscore(g_dvol)

            for bulls, bears, label in self.config.resolved_leveraged_pairs():
                b_dvol = _group_dvol(bulls)
                s_dvol = _group_dvol(bears)
                if b_dvol is None or s_dvol is None:
                    continue
                spread = b_dvol - s_dvol
                ratio = safe_ratio(b_dvol, b_dvol + s_dvol)
                agg_cols[f"etf_{label}_dvol_spread"] = spread
                agg_cols[f"etf_{label}_dvol_spread_5d"] = rolling_sum(spread, ret_w)
                agg_cols[f"etf_{label}_dvol_spread_z"] = self._zscore(spread)
                agg_cols[f"etf_{label}_bull_share"] = ratio
                agg_cols[f"etf_{label}_bull_share_z"] = self._zscore(ratio)

        vol_list = groups.get("vol", [])
        if vol_list:
            vix_sym = "^VIX" if "^VIX" in vol_list else vol_list[0]
            remaining_vol = [s for s in vol_list if s != vix_sym]
            vix3m_sym = "^VIX3M" if "^VIX3M" in remaining_vol else (remaining_vol[0] if remaining_vol else "")
            if vix_sym in close_df.columns:
                vix_s = pd.to_numeric(close_df[vix_sym], errors="coerce")
                agg_cols["vol_vix"] = vix_s
                agg_cols["vol_vix_z"] = self._zscore(vix_s)
            if vix3m_sym and vix3m_sym in close_df.columns:
                agg_cols["vol_vix3m"] = pd.to_numeric(close_df[vix3m_sym], errors="coerce")
            if {"vol_vix", "vol_vix3m"}.issubset(agg_cols.keys()):
                term_spread = agg_cols["vol_vix3m"] - agg_cols["vol_vix"]
                agg_cols["vol_vix_term_spread"] = term_spread
                agg_cols["vol_vix_ratio"] = safe_ratio(agg_cols["vol_vix"], agg_cols["vol_vix3m"])
                agg_cols["vol_vix_term_spread_z"] = self._zscore(term_spread)

        out_agg = (
            pd.DataFrame(agg_cols, index=close_df.index)
            if agg_cols
            else pd.DataFrame(index=close_df.index)
        )
        out_agg.index.name = "Date"
        self.last_etf_aggregates_df = out_agg.copy()
        return out_agg

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        market_plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.etf_market_previous_output_path,
            date_col="date",
        )
        agg_plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.etf_aggregates_previous_output_path,
            date_col="Date",
        )
        print(f"[etf_market_daily] Plans: etf_market={market_plan.action} | etf_aggregates={agg_plan.action}")
        needed = [p for p in (market_plan, agg_plan) if p.action != "skip"]
        if save_outputs and not needed:
            return {"status": "skipped", "market_plan": market_plan, "aggregates_plan": agg_plan}

        fetch_start, fetch_end = compute_fetch_window(
            self.config.start_date,
            self.config.end_date,
            (market_plan, agg_plan),
            warmup_days=self.config.warmup_days,
        )
        market = self.fetch_etf_prices(fetch_start or self.config.start_date, fetch_end)
        agg_df = self.build_signals(market["close"], market["volume"])

        m_merged = pd.DataFrame()
        agg_merged = pd.DataFrame()
        if save_outputs:
            if market_plan.action != "skip" and self.config.etf_market_output_path:
                sliced_mkt = filter_long_df_by_date_col(
                    self.last_etf_market_df,
                    market_plan.fetch_start,
                    market_plan.fetch_end,
                    date_col="date",
                )
                m_merged = merge_and_write_long_csv(
                    sliced_mkt,
                    self.config.etf_market_output_path,
                    existing_path=self.config.etf_market_previous_output_path,
                    date_col="date",
                    key_cols=("date", "etf_ticker"),
                )
            elif (
                self.config.etf_market_previous_output_path
                and Path(self.config.etf_market_previous_output_path).is_file()
            ):
                m_merged = pd.read_csv(self.config.etf_market_previous_output_path)

            agg_merged = save_or_load_date_csv(
                agg_df,
                agg_plan,
                self.config.etf_aggregates_output_path,
                self.config.etf_aggregates_previous_output_path,
            )
            print(
                f"[etf_market_daily] Saved etf_market={len(m_merged)} ({market_plan.action}), "
                f"etf_aggregates={len(agg_merged)} ({agg_plan.action})."
            )

        status = "incremental" if any(p.action == "incremental" for p in needed) else "fresh"
        return {
            "status": status,
            "market_plan": market_plan,
            "aggregates_plan": agg_plan,
            "etf_market_rows": len(m_merged),
            "etf_aggregates_rows": len(agg_merged),
            "etf_market": self.last_etf_market_df,
            "etf_aggregates": self.last_etf_aggregates_df,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ETFMarketDailyMonitor standalone or from pipeline JSON.")
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_etf_market_daily_config

        cfg = to_etf_market_daily_config(parse_pipeline_config(args.config).etf_market_daily)
    else:
        cfg = ETFMarketDailyConfig()
    summary = ETFMarketDailyMonitor(cfg).run()
    print(f"[etf_market_daily] status={summary.get('status')}")
