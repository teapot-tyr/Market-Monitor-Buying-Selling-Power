from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from data_source_tool.fed_data_source import FedDataSource, load_fed_source_config
from util.math_tools import (
    align_to_business_days,
    net_liquidity_balance,
    pct_return,
    realized_volatility,
    rolling_sum,
    rolling_zscore,
    safe_ratio,
    safe_spread,
)
from util.updating_utils import (
    align_blocks_to_index,
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
)


@dataclass
class FREDIndexDailyConfig:
    """Configuration for fred_daily_liquidity_and_index.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "fred_daily_liquidity_and_index.csv")
    warmup_days: int = 400
    z_window_daily: int = 60
    z_clip: float = 3.0
    z_min_periods_divisor: int = 3
    z_min_periods_floor: int = 4
    ret_window_days: int = 5
    rvol_window_days: int = 20
    trading_days_per_year: int = 252
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"
    vol_tickers: List[str] = field(default_factory=list)
    rates_tickers: List[str] = field(default_factory=list)
    equity_tickers: List[str] = field(default_factory=list)
    credit_tickers: List[str] = field(default_factory=list)
    commodity_tickers: List[str] = field(default_factory=list)
    currency_tickers: List[str] = field(default_factory=list)

    def resolved_index_groups(self) -> Dict[str, List[str]]:
        raw_groups = {
            "vol": self.vol_tickers,
            "rates": self.rates_tickers,
            "equity": self.equity_tickers,
            "credit": self.credit_tickers,
            "commodity": self.commodity_tickers,
            "currency": self.currency_tickers,
        }
        groups: Dict[str, List[str]] = {}
        for group_name, tickers in raw_groups.items():
            cleaned = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
            if cleaned:
                groups[group_name] = cleaned
        return groups

    def resolved_non_vol_index_tickers(self) -> List[str]:
        non_vol = [
            *self.rates_tickers,
            *self.equity_tickers,
            *self.credit_tickers,
            *self.commodity_tickers,
            *self.currency_tickers,
        ]
        return list(dict.fromkeys(str(t).strip().upper() for t in non_vol if str(t).strip()))


class FREDIndexDailyMonitor:
    """Builds daily Fed ON RRP / net liquidity plus FRED index_tickers signals on FRED's own dates."""

    _FRED_DAILY_ALIASES = frozenset({"walcl", "wtregen", "rrpontsyd"})
    _FRED_DAILY_OUTPUT_COLS = frozenset(
        {
            "rrpontsyd",
            "net_liquidity_raw",
            "net_liquidity_z",
            "mmf_proxy_rrp_chg_1d",
            "mmf_proxy_rrp_chg_5d",
            "mmf_proxy_rrp_chg_z",
        }
    )

    def __init__(self, config: FREDIndexDailyConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def _get_fed_source(self) -> FedDataSource:
        p = (
            self.config.fed_config_path
            if (self.config.fed_config_path and Path(self.config.fed_config_path).is_file())
            else None
        )
        return FedDataSource(load_fed_source_config(p))

    def _zscore(self, series: pd.Series) -> pd.Series:
        return rolling_zscore(
            series,
            window=self.config.z_window_daily,
            clip=self.config.z_clip,
            min_periods_floor=self.config.z_min_periods_floor,
            min_periods_divisor=self.config.z_min_periods_divisor,
        )

    def fetch_daily_liquidity(self, start_date: str, end_date: str) -> pd.DataFrame:
        fed_src = self._get_fed_source()
        subset_map = {
            k: v
            for k, v in fed_src.config.fred_series.items()
            if k in self._FRED_DAILY_ALIASES
        }
        if not subset_map:
            return pd.DataFrame()
        raw_df = fed_src.fetch_fred_series_raw(
            start_date=start_date,
            end_date=end_date,
            series_map=subset_map,
        )
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()
        aligned = align_to_business_days(raw_df)
        out_cols: Dict[str, pd.Series] = {}
        if "rrpontsyd" in aligned.columns:
            out_cols["rrpontsyd"] = pd.to_numeric(aligned["rrpontsyd"], errors="coerce")
            rrp_chg = out_cols["rrpontsyd"].diff()
            out_cols["mmf_proxy_rrp_chg_1d"] = rrp_chg
            out_cols["mmf_proxy_rrp_chg_5d"] = rolling_sum(rrp_chg, self.config.ret_window_days)
            out_cols["mmf_proxy_rrp_chg_z"] = self._zscore(rrp_chg)
        if {"walcl", "wtregen", "rrpontsyd"}.issubset(aligned.columns):
            net_liq = net_liquidity_balance(
                aligned["walcl"], aligned["wtregen"], aligned["rrpontsyd"]
            )
            out_cols["net_liquidity_raw"] = net_liq
            out_cols["net_liquidity_z"] = self._zscore(net_liq)
        if not out_cols:
            return pd.DataFrame()
        return pd.DataFrame(out_cols, index=aligned.index).dropna(how="all")

    def fetch_index_and_vol_signals(self, start_date: str, end_date: str) -> pd.DataFrame:
        def _clean_group(tickers: List[str]) -> List[str]:
            return list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))

        def _tok(sym: str) -> str:
            return re.sub(r"[^a-z0-9._-]+", "_", str(sym).strip().lower()).strip("_") or "idx"

        vol_list = _clean_group(self.config.vol_tickers)
        rates_list = _clean_group(self.config.rates_tickers)
        equity_list = _clean_group(self.config.equity_tickers)
        credit_list = _clean_group(self.config.credit_tickers)
        commodity_list = _clean_group(self.config.commodity_tickers)
        currency_list = _clean_group(self.config.currency_tickers)
        all_idx = list(
            dict.fromkeys(
                [*vol_list, *rates_list, *equity_list, *credit_list, *commodity_list, *currency_list]
            )
        )
        if not all_idx:
            return pd.DataFrame()

        series_map = {_tok(sym): sym for sym in all_idx}
        raw_df = self._get_fed_source().fetch_fred_series_raw(
            start_date=start_date,
            end_date=end_date,
            series_map=series_map,
        )
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()

        b_idx = pd.date_range(raw_df.index.min(), raw_df.index.max(), freq="B")
        aligned = raw_df.sort_index().reindex(b_idx).ffill()

        cols: Dict[str, pd.Series] = {}
        ret_w = self.config.ret_window_days
        rvol_w = self.config.rvol_window_days

        if vol_list:
            vix_col = _tok(vol_list[0])
            vix3m_col = _tok(vol_list[1]) if len(vol_list) >= 2 else ""
            if vix_col in aligned.columns:
                vix_s = pd.to_numeric(aligned[vix_col], errors="coerce")
                cols["idx_vol_vix"] = vix_s
                cols["idx_vol_vix_z"] = self._zscore(vix_s)
            if vix3m_col and vix3m_col in aligned.columns:
                cols["idx_vol_vix3m"] = pd.to_numeric(aligned[vix3m_col], errors="coerce")
            if {"idx_vol_vix", "idx_vol_vix3m"}.issubset(cols.keys()):
                term_spread = cols["idx_vol_vix3m"] - cols["idx_vol_vix"]
                cols["idx_vol_term_spread"] = term_spread
                cols["idx_vol_ratio"] = safe_ratio(cols["idx_vol_vix"], cols["idx_vol_vix3m"])
                cols["idx_vol_term_spread_z"] = self._zscore(term_spread)

        for sym in rates_list:
            col = _tok(sym)
            if col not in aligned.columns:
                continue
            s = pd.to_numeric(aligned[col], errors="coerce")
            cols[f"idx_{col}"] = s
            cols[f"idx_{col}_chg_1d"] = s.diff(1)
            cols[f"idx_{col}_chg_5d"] = s.diff(ret_w)
        rate_spreads = (
            ("dgs10", "dgs1", "idx_curve_10y_1y"),
            ("dgs10", "sofr", "idx_spread_10y_sofr"),
            ("dgs10", "dff", "idx_spread_10y_dff"),
            ("iorb", "dff", "idx_iorb_minus_dff"),
            ("sofr", "iorb", "idx_sofr_minus_iorb"),
            ("sofr", "dff", "idx_sofr_minus_dff"),
            ("dtb3", "dgs10", "idx_mmf_proxy_cash_yield_spread_3m_10y"),
        )
        for left, right, out_col in rate_spreads:
            if {left, right}.issubset(aligned.columns):
                cols[out_col] = safe_spread(aligned[left], aligned[right])

        for sym in credit_list:
            col = _tok(sym)
            if col not in aligned.columns:
                continue
            s = pd.to_numeric(aligned[col], errors="coerce")
            cols[f"idx_{col}"] = s
            if "triv" in col:
                r1 = pct_return(s, 1)
                cols[f"idx_{col}_ret_1d"] = r1
                cols[f"idx_{col}_ret_5d"] = pct_return(s, ret_w)
                cols[f"idx_{col}_rvol_20d"] = realized_volatility(
                    r1, window=rvol_w, trading_days_per_year=self.config.trading_days_per_year
                )
            else:
                cols[f"idx_{col}_chg_1d"] = s.diff(1)
                cols[f"idx_{col}_chg_5d"] = s.diff(ret_w)
        if "bamlcc0a0cmtriv" in aligned.columns:
            cols["idx_ig_tr_ret_5d"] = pct_return(aligned["bamlcc0a0cmtriv"], ret_w)
        if "bamlhyh0a0hym2triv" in aligned.columns:
            cols["idx_hy_tr_ret_5d"] = pct_return(aligned["bamlhyh0a0hym2triv"], ret_w)
        if {"idx_hy_tr_ret_5d", "idx_ig_tr_ret_5d"}.issubset(cols.keys()):
            cols["idx_hy_vs_ig_tr_5d"] = cols["idx_hy_tr_ret_5d"] - cols["idx_ig_tr_ret_5d"]
        if {"bamlh0a0hym2", "bamlc0a0cm"}.issubset(aligned.columns):
            cols["idx_hy_minus_ig_oas"] = safe_spread(aligned["bamlh0a0hym2"], aligned["bamlc0a0cm"])

        for sym in [*equity_list, *commodity_list, *currency_list]:
            col = _tok(sym)
            if col not in aligned.columns:
                continue
            s = pd.to_numeric(aligned[col], errors="coerce")
            r1 = pct_return(s, 1)
            cols[f"idx_{col}"] = s
            cols[f"idx_{col}_ret_1d"] = r1
            cols[f"idx_{col}_ret_5d"] = pct_return(s, ret_w)
            cols[f"idx_{col}_rvol_20d"] = realized_volatility(
                r1, window=rvol_w, trading_days_per_year=self.config.trading_days_per_year
            )
        if {"idx_sp500_ret_5d", "idx_ig_tr_ret_5d"}.issubset(cols.keys()):
            cols["idx_sp500_vs_ig_tr_5d"] = cols["idx_sp500_ret_5d"] - cols["idx_ig_tr_ret_5d"]

        out = pd.DataFrame(cols, index=aligned.index)
        out.index.name = "Date"
        return out

    def build_signals(self, start_date: str, end_date: str) -> pd.DataFrame:
        fetch_start = (
            pd.Timestamp(start_date) - pd.Timedelta(days=max(0, self.config.warmup_days))
        ).strftime("%Y-%m-%d")
        fred_daily_part = self.fetch_daily_liquidity(fetch_start, end_date)
        index_df = self.fetch_index_and_vol_signals(fetch_start, end_date)
        idx_parts = [f.index for f in (fred_daily_part, index_df) if f is not None and not f.empty]
        if not idx_parts:
            self.last_df = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
            return self.last_df
        own_index = (
            idx_parts[0]
            if len(idx_parts) == 1
            else idx_parts[0].union(idx_parts[1]).sort_values().unique()
        )
        self.last_df = align_blocks_to_index(
            [(fred_daily_part, "fred", True), (index_df, "", True)],
            own_index,
        )
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[fred_index_daily] Plan={plan.action} | {plan.reason}")
        if save_outputs and plan.action == "skip":
            return {"status": "skipped", "plan": plan}

        fetch_start, fetch_end = compute_fetch_window(
            self.config.start_date,
            self.config.end_date,
            [plan],
            warmup_days=self.config.warmup_days if plan.action == "incremental" else 0,
        )
        df = self.build_signals(
            fetch_start or self.config.start_date,
            fetch_end or effective_end_date(self.config.end_date),
        )
        saved = (
            save_or_load_date_csv(
                df, plan, self.config.output_path, self.config.previous_output_path
            )
            if save_outputs
            else df
        )
        print(f"[fred_index_daily] Saved {len(saved)} rows ({plan.action}) -> {self.config.output_path}")
        return {
            "status": plan.action,
            "plan": plan,
            "rows": len(saved),
            "output_path": self.config.output_path,
            "df": saved,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FREDIndexDailyMonitor standalone or from pipeline JSON.")
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_fred_index_daily_config

        cfg = to_fred_index_daily_config(parse_pipeline_config(args.config).fred_index_daily)
    else:
        cfg = FREDIndexDailyConfig()
    summary = FREDIndexDailyMonitor(cfg).run()
    print(f"[fred_index_daily] status={summary.get('status')}, rows={summary.get('rows', 0)}")
