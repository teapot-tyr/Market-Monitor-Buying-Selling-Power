from __future__ import annotations

import argparse
import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_source_tool.holdings_data_source import (
    DEFAULT_USER_AGENT,
    HoldingsDataSource,
    IndexSpec,
    load_holdings_source_config,
    load_index_mapping,
    normalize_yf_ticker,
    parse_index_specs,
)
from util.updating_utils import (
    filter_long_df_by_date_col,
    inspect_previous_output,
    resolve_update_window,
)
from data_source_tool.yfinance_data_source import (
    YFinanceDataSource,
    extract_trading_dates,
    load_yfinance_source_config,
)


DEFAULT_VWAP_OUTPUT_FILENAMES: Dict[str, str] = {
    "constituents": "index_constituents_{date}.csv",
    "etf_long": "etf_daily_vwap_{interval}.csv",
    "etf_wide": "etf_daily_vwap_wide_{interval}.csv",
    "stocks_long": "merged_IndexETF_constituents_stocks_daily_vwap_{interval}.csv",
    "stocks_wide": "merged_IndexETF_constituents_stocks_daily_vwap_wide_{interval}.csv",
    "proxy_long": "index_proxy_daily_vwap_{interval}.csv",
    "proxy_wide": "index_proxy_daily_vwap_wide_{interval}.csv",
}


@dataclass
class VWAPConfig:
    """Configuration for index, ETF, and top-N constituent VWAP calculations."""

    index_specs: Tuple[IndexSpec, ...] = ()
    index_mapping_path: Optional[str] = "data_source_tool/index_mapping.json"
    holdings_urls: Dict[str, str] = field(default_factory=dict)
    holdings_config_path: Optional[str] = "data_source_tool/holdings_source_config.json"
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    output_filenames: Dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_VWAP_OUTPUT_FILENAMES)
    )
    previous_output_paths: Dict[str, Dict[str, str]] = field(default_factory=dict)
    intervals: Tuple[str, ...] = ("1d", "5m")
    include_proxy: bool = True
    top_n: int = 30
    period_daily: str = "60d"
    period_intraday: str = "60d"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    auto_adjust: bool = False
    normalize_components_weight: bool = False
    market_tz: str = "America/New_York"
    download_batch_size: int = 60
    request_timeout: int = 20
    output_dir: str = "outputs"
    user_agent: str = DEFAULT_USER_AGENT


def compute_bar_average_price(df: pd.DataFrame) -> pd.Series:
    """Compute bar typical price as the equal-weighted average of High, Low, and Close."""
    high = pd.to_numeric(df["High"], errors="coerce")
    low = pd.to_numeric(df["Low"], errors="coerce")
    close = pd.to_numeric(df["Close"], errors="coerce")
    return (high + low + close) / 3.0


def compute_daily_vwap(
    ohlcv_df: pd.DataFrame,
    market_tz: str = "America/New_York",
    volume_override: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Aggregate OHLCV bars into daily VWAP using (High + Low + Close) / 3 as bar price.

    Returns a DataFrame indexed by trading Date with columns:
    ['BarCount', 'TotalVolume', 'MeanBarPrice', 'Close', 'DailyVWAP'].
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame(
            columns=["BarCount", "TotalVolume", "MeanBarPrice", "Close", "DailyVWAP"]
        )

    df = ohlcv_df.copy()
    bar_price = compute_bar_average_price(df)
    close_series = pd.to_numeric(df["Close"], errors="coerce")

    if volume_override is not None:
        volume = pd.to_numeric(volume_override.reindex(df.index), errors="coerce").fillna(0.0)
    else:
        volume = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)

    valid = bar_price.notna() & volume.notna()
    if not valid.any():
        return pd.DataFrame(
            columns=["BarCount", "TotalVolume", "MeanBarPrice", "Close", "DailyVWAP"]
        )

    work = pd.DataFrame(
        {
            "Date": extract_trading_dates(df.index[valid], market_tz=market_tz).values,
            "BarPrice": bar_price[valid].values,
            "Close": close_series[valid].values,
            "Volume": volume[valid].clip(lower=0.0).values,
        }
    )
    work["DollarVol"] = work["BarPrice"] * work["Volume"]

    grouped = work.groupby("Date", sort=True)
    out = pd.DataFrame(
        {
            "BarCount": grouped["BarPrice"].count(),
            "TotalVolume": grouped["Volume"].sum(),
            "MeanBarPrice": grouped["BarPrice"].mean(),
            "Close": grouped["Close"].last(),
            "_DollarVolSum": grouped["DollarVol"].sum(),
        }
    )
    out["DailyVWAP"] = np.where(
        out["TotalVolume"] > 0.0,
        out["_DollarVolSum"] / out["TotalVolume"],
        np.nan,
    )
    return out.drop(columns=["_DollarVolSum"])


class IndexVWAPCalculator:
    """Pipeline for computing ETF, merged top-N constituent, and proxy index daily VWAPs."""

    def __init__(self, config: Optional[VWAPConfig] = None):
        self.config = config or VWAPConfig()
        self.headers = {"User-Agent": self.config.user_agent}
        self._resolved_specs: Optional[Tuple[IndexSpec, ...]] = None

    def _get_yf_source(self) -> YFinanceDataSource:
        cfg_path = (
            self.config.yfinance_config_path
            if (self.config.yfinance_config_path and Path(self.config.yfinance_config_path).is_file())
            else None
        )
        yf_cfg = load_yfinance_source_config(
            cfg_path,
            overrides={
                "download_batch_size": self.config.download_batch_size,
                "period_daily": self.config.period_daily,
                "period_intraday": self.config.period_intraday,
                "market_tz": self.config.market_tz,
                "request_timeout": self.config.request_timeout,
                "user_agent": self.config.user_agent,
            },
        )
        return YFinanceDataSource(yf_cfg)

    def _get_holdings_source(self) -> HoldingsDataSource:
        cfg_path = (
            self.config.holdings_config_path
            if (self.config.holdings_config_path and Path(self.config.holdings_config_path).is_file())
            else None
        )
        h_cfg = load_holdings_source_config(
            cfg_path,
            overrides={
                "holdings_urls": dict(self.config.holdings_urls) if self.config.holdings_urls else None,
                "request_timeout": self.config.request_timeout,
                "user_agent": self.config.user_agent,
            },
        )
        return HoldingsDataSource(h_cfg)

    def active_index_specs(self) -> Tuple[IndexSpec, ...]:
        """Return index specs from config or dedicated index_mapping_path JSON."""
        if self._resolved_specs is not None:
            return self._resolved_specs
        if not self.config.index_specs and self.config.index_mapping_path:
            self._resolved_specs = load_index_mapping(self.config.index_mapping_path)
        else:
            self._resolved_specs = tuple(self.config.index_specs)
        return self._resolved_specs

    def resolve_output_paths(
        self,
        interval: str,
        release_date: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Resolve all CSV output paths for a given interval from config.output_filenames."""
        out_dir = Path(self.config.output_dir)
        templates = {**DEFAULT_VWAP_OUTPUT_FILENAMES, **self.config.output_filenames}
        ymd = (release_date or dt.date.today().strftime("%Y-%m-%d")).replace("-", "")
        return {
            key: out_dir / tmpl.format(interval=interval, date=ymd, release_date=ymd)
            for key, tmpl in templates.items()
        }

    def find_latest_constituents_file(self) -> Tuple[Optional[Path], Optional[str]]:
        """Locate the most recent versioned index_constituents_yyyymmdd.csv snapshot in output_dir."""
        out_dir = Path(self.config.output_dir)
        if not out_dir.is_dir():
            return None, None
        templates = {**DEFAULT_VWAP_OUTPUT_FILENAMES, **self.config.output_filenames}
        tmpl = templates["constituents"]
        pattern_str = re.escape(tmpl)
        pattern_str = pattern_str.replace(re.escape("{date}"), r"(?P<ymd>\d{8})")
        pattern_str = pattern_str.replace(re.escape("{release_date}"), r"(?P<ymd>\d{8})")
        regex = re.compile(f"^{pattern_str}$")
        dated_matches: List[Tuple[str, Path]] = []
        for p in out_dir.iterdir():
            if not p.is_file():
                continue
            m = regex.match(p.name)
            if m:
                ymd = m.groupdict().get("ymd") or ""
                dated_matches.append((ymd, p))
        if not dated_matches:
            return None, None
        dated_matches.sort(key=lambda item: (item[0], item[1].name))
        best_ymd, best_path = dated_matches[-1]
        rel_str = f"{best_ymd[:4]}-{best_ymd[4:6]}-{best_ymd[6:8]}" if len(best_ymd) == 8 else None
        return best_path, rel_str

    @staticmethod
    def _extract_release_date(constituents_df: Optional[pd.DataFrame]) -> str:
        if (
            constituents_df is not None
            and not constituents_df.empty
            and "ConstituentsReleaseDate" in constituents_df.columns
        ):
            vals = constituents_df["ConstituentsReleaseDate"].dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            if not vals.empty:
                return str(vals.max())
        return dt.date.today().strftime("%Y-%m-%d")

    def sync_constituents_snapshot(
        self,
        constituents_df: pd.DataFrame,
        save_csv: bool = True,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Compare new constituents against the latest index_constituents_yyyymmdd.csv.

        If unchanged, leaves existing snapshot untouched and returns its release date.
        If new or changed, writes a new dated snapshot and returns the new release date.
        """
        if constituents_df is None or constituents_df.empty:
            return pd.DataFrame(), dt.date.today().strftime("%Y-%m-%d")

        candidate_rel_date = self._extract_release_date(constituents_df)
        latest_path, latest_file_date = self.find_latest_constituents_file()

        out_df = constituents_df.copy()
        if latest_path is not None and latest_path.is_file():
            try:
                existing_df = pd.read_csv(latest_path)
            except Exception:
                existing_df = pd.DataFrame()
            if not existing_df.empty and HoldingsDataSource.constituents_equal(existing_df, out_df):
                kept_rel_date = (
                    self._extract_release_date(existing_df)
                    if "ConstituentsReleaseDate" in existing_df.columns
                    else (latest_file_date or candidate_rel_date)
                )
                out_df["ConstituentsReleaseDate"] = kept_rel_date
                return out_df, kept_rel_date

        out_df["ConstituentsReleaseDate"] = candidate_rel_date
        if save_csv:
            interval_ref = self.config.intervals[0] if self.config.intervals else "1d"
            target_path = self.resolve_output_paths(
                interval_ref, release_date=candidate_rel_date
            )["constituents"]
            target_path.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(target_path, index=False)
        return out_df, candidate_rel_date

    def fetch_all_top_constituents(self) -> pd.DataFrame:
        """Delegate constituent retrieval to HoldingsDataSource."""
        return self._get_holdings_source().fetch_index_top_constituents(
            self.active_index_specs(),
            top_n=self.config.top_n,
        )

    @staticmethod
    def merge_constituent_tickers(constituents_df: pd.DataFrame) -> List[str]:
        """Merge and deduplicate Yahoo Finance tickers across all index top-N lists."""
        return HoldingsDataSource.merge_constituent_tickers(constituents_df)

    def download_ohlcv_bars(
        self,
        tickers: Iterable[str],
        interval: str,
    ) -> Dict[str, pd.DataFrame]:
        """Delegate batched OHLCV bar downloads to YFinanceDataSource."""
        return self._get_yf_source().download_ohlcv_bars(
            tickers=tickers,
            interval=interval,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            auto_adjust=self.config.auto_adjust,
        )

    def calculate_etf_daily_vwap(
        self,
        interval: str = "1d",
        prefetched_bars: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Compute daily VWAP for each index's tracking ETFs."""
        etf_to_index: Dict[str, str] = {}
        all_etfs: List[str] = []
        for spec in self.active_index_specs():
            for etf in spec.etfs:
                etf_to_index[etf] = spec.name
                all_etfs.append(etf)

        bars = (
            prefetched_bars
            if prefetched_bars is not None
            else self.download_ohlcv_bars(all_etfs, interval=interval)
        )

        rows: List[pd.DataFrame] = []
        for etf in all_etfs:
            df = bars.get(etf)
            if df is None or df.empty:
                continue
            daily = compute_daily_vwap(df, market_tz=self.config.market_tz).reset_index()
            daily.insert(1, "Index", etf_to_index[etf])
            daily.insert(2, "ETF", etf)
            daily.insert(3, "Interval", interval)
            rows.append(daily)

        if not rows:
            return pd.DataFrame(), bars
        return pd.concat(rows, ignore_index=True), bars

    def calculate_merged_stocks_daily_vwap(
        self,
        constituents_df: pd.DataFrame,
        interval: str = "1d",
        prefetched_bars: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Compute daily VWAP for all unique stocks across merged constituent lists."""
        merged_tickers = self.merge_constituent_tickers(constituents_df)
        rel_date = self._extract_release_date(constituents_df)
        bars = (
            prefetched_bars
            if prefetched_bars is not None
            else self.download_ohlcv_bars(merged_tickers, interval=interval)
        )

        rows: List[pd.DataFrame] = []
        for sym in merged_tickers:
            df = bars.get(sym)
            if df is None or df.empty:
                continue
            daily = compute_daily_vwap(df, market_tz=self.config.market_tz).reset_index()
            daily.insert(1, "Ticker", sym)
            daily.insert(2, "Interval", interval)
            daily.insert(3, "ConstituentsReleaseDate", rel_date)
            rows.append(daily)

        if not rows:
            return pd.DataFrame(), bars
        return pd.concat(rows, ignore_index=True), bars

    def calculate_raw_index_proxy_vwap(
        self,
        constituents_df: pd.DataFrame,
        etf_bars: Optional[Dict[str, pd.DataFrame]] = None,
        stock_bars: Optional[Dict[str, pd.DataFrame]] = None,
        interval: str = "5m",
    ) -> pd.DataFrame:
        """
        Compute daily proxy VWAP for each raw index at the given bar interval.

        Bar price: (High + Low + Close) / 3 of the raw index bar.
        Bar proxy volume: sum(w_i * Volume_{i,bar}) across top-N stocks + sum(Volume_{etf,bar}).
        """
        specs = self.active_index_specs()
        raw_tickers = [spec.raw_ticker for spec in specs]
        raw_bars = self.download_ohlcv_bars(raw_tickers, interval=interval)

        if etf_bars is None:
            needed_etfs = [etf for spec in specs for etf in spec.etfs]
            etf_bars = self.download_ohlcv_bars(needed_etfs, interval=interval)

        if stock_bars is None:
            merged_tickers = self.merge_constituent_tickers(constituents_df)
            stock_bars = self.download_ohlcv_bars(merged_tickers, interval=interval)

        rel_date = self._extract_release_date(constituents_df)
        frames: List[pd.DataFrame] = []
        for spec in specs:
            idx_df = raw_bars.get(spec.raw_ticker)
            if idx_df is None or idx_df.empty:
                continue

            bar_index = idx_df.index
            sub_const = constituents_df[constituents_df["Index"] == spec.name].copy()
            weights = sub_const.set_index("YFTicker")["WeightDecimal"].copy()
            if self.config.normalize_components_weight and weights.sum() > 0:
                weights = weights / weights.sum()

            weighted_stock_vol = pd.Series(0.0, index=bar_index)
            for sym, w in weights.items():
                sdf = stock_bars.get(sym)
                if sdf is None or sdf.empty or "Volume" not in sdf:
                    continue
                svol = pd.to_numeric(sdf["Volume"], errors="coerce").reindex(bar_index).fillna(0.0)
                weighted_stock_vol = weighted_stock_vol + (w * svol.clip(lower=0.0))

            etf_vol = pd.Series(0.0, index=bar_index)
            for etf in spec.etfs:
                edf = etf_bars.get(etf)
                if edf is None or edf.empty or "Volume" not in edf:
                    continue
                evol = pd.to_numeric(edf["Volume"], errors="coerce").reindex(bar_index).fillna(0.0)
                etf_vol = etf_vol + evol.clip(lower=0.0)

            proxy_vol = weighted_stock_vol + etf_vol

            daily_proxy = compute_daily_vwap(
                idx_df,
                market_tz=self.config.market_tz,
                volume_override=proxy_vol,
            ).reset_index()

            dates = extract_trading_dates(bar_index, market_tz=self.config.market_tz)
            comp_df = pd.DataFrame(
                {
                    "Date": dates.values,
                    "WeightedConstituentsVolume": weighted_stock_vol.values,
                    "ETFVolume": etf_vol.values,
                }
            )
            comp_daily = comp_df.groupby("Date", sort=True).sum().reset_index()

            merged_daily = daily_proxy.merge(comp_daily, on="Date", how="left")
            merged_daily.insert(1, "Index", spec.name)
            merged_daily.insert(2, "RawTicker", spec.raw_ticker)
            merged_daily.insert(3, "ETFs", "|".join(spec.etfs))
            merged_daily.insert(4, "ConstituentsWeightSum", float(weights.sum()))
            merged_daily.insert(5, "Interval", interval)
            merged_daily.insert(6, "ConstituentsReleaseDate", rel_date)
            merged_daily = merged_daily.rename(
                columns={"TotalVolume": "ProxyTotalVolume", "DailyVWAP": "ProxyDailyVWAP"}
            )
            frames.append(merged_daily)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def calculate_interval(
        self,
        interval: str = "1d",
        include_raw_proxy: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Run Parts 1, 2, and (optionally) 3 for the given interval."""
        specs = self.active_index_specs()
        print(f"[1/4] Fetching top-{self.config.top_n} constituents for {len(specs)} indexes...")
        constituents_df = self.fetch_all_top_constituents()
        merged_tickers = self.merge_constituent_tickers(constituents_df)
        print(
            f"      Collected {len(constituents_df)} constituent rows -> "
            f"{len(merged_tickers)} unique merged tickers."
        )

        print(f"[2/4] Calculating ETF daily VWAP (interval={interval})...")
        etf_vwap_df, etf_bars = self.calculate_etf_daily_vwap(interval=interval)

        print(f"[3/4] Calculating merged top-{self.config.top_n} stocks daily VWAP (interval={interval})...")
        stocks_vwap_df, stock_bars = self.calculate_merged_stocks_daily_vwap(
            constituents_df, interval=interval
        )

        proxy_vwap_df = pd.DataFrame()
        if include_raw_proxy:
            print(f"[4/4] Calculating raw index proxy daily VWAP (interval={interval})...")
            proxy_vwap_df = self.calculate_raw_index_proxy_vwap(
                constituents_df,
                etf_bars=etf_bars,
                stock_bars=stock_bars,
                interval=interval,
            )

        return {
            "constituents": constituents_df,
            "etf_vwap": etf_vwap_df,
            "stocks_vwap": stocks_vwap_df,
            "proxy_vwap": proxy_vwap_df,
        }

    @staticmethod
    def merge_and_save_vwap_csv(
        new_long_df: pd.DataFrame,
        long_out_path: Path,
        wide_out_path: Path,
        entity_col: str,
        value_col: str,
        existing_long_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """Merge long VWAP rows with an existing CSV, write long CSV and wide pivot CSV."""
        long_out_path.parent.mkdir(parents=True, exist_ok=True)

        frames: List[pd.DataFrame] = []
        if existing_long_path and Path(existing_long_path).is_file():
            old_df = pd.read_csv(existing_long_path)
            if not old_df.empty:
                old_df["Date"] = pd.to_datetime(old_df["Date"]).dt.strftime("%Y-%m-%d")
                frames.append(old_df)

        if new_long_df is not None and not new_long_df.empty:
            clean_new = new_long_df.copy()
            clean_new["Date"] = pd.to_datetime(clean_new["Date"]).dt.strftime("%Y-%m-%d")
            frames.append(clean_new)

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset=["Date", entity_col], keep="last")
        combined = combined.sort_values(["Date", entity_col]).reset_index(drop=True)
        combined.to_csv(long_out_path, index=False)

        wide = combined.pivot(index="Date", columns=entity_col, values=value_col).sort_index()
        wide.to_csv(wide_out_path)
        return combined

    def _run_subinterval(
        self,
        interval: str,
        include_proxy: bool,
        save_csv: bool = True,
    ) -> Dict[str, object]:
        prev_map = self.config.previous_output_paths.get(interval, {})
        target_keys = ["etf", "stocks"] + (["proxy"] if include_proxy else [])
        plans = {}
        for key in target_keys:
            exists, latest = inspect_previous_output(prev_map.get(key), date_col="Date")
            plans[key] = resolve_update_window(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                file_exists=exists,
                latest_existing_date=latest,
            )

        plan_desc = ", ".join(f"{k}={p.action}" for k, p in plans.items())
        print(f"[index_vwap_calculator:{interval}] Plans: {plan_desc}")

        target_statuses = {
            k: ("skipped" if p.action == "skip" else p.action) for k, p in plans.items()
        }
        needed_plans = [p for p in plans.values() if p.action != "skip"]
        if not needed_plans:
            return {
                "status": "skipped",
                "plans": plans,
                "target_statuses": target_statuses,
            }

        orig_start, orig_end = self.config.start_date, self.config.end_date
        fetch_starts = [p.fetch_start for p in needed_plans if p.fetch_start is not None]
        fetch_ends = [p.fetch_end for p in needed_plans if p.fetch_end is not None]
        pull_start = min(fetch_starts) if fetch_starts else None
        pull_end = max(fetch_ends) if fetch_ends else None
        self.config.start_date = pull_start.strftime("%Y-%m-%d") if pull_start else orig_start
        if pull_end is not None:
            self.config.end_date = pull_end.strftime("%Y-%m-%d")

        run_proxy = include_proxy and plans["proxy"].action != "skip"
        try:
            results = self.calculate_interval(
                interval=interval,
                include_raw_proxy=run_proxy,
            )
        finally:
            self.config.start_date, self.config.end_date = orig_start, orig_end

        etf_merged = results.get("etf_vwap", pd.DataFrame())
        stocks_merged = results.get("stocks_vwap", pd.DataFrame())
        proxy_merged = results.get("proxy_vwap", pd.DataFrame())

        if save_csv:
            constituents_df = results.get("constituents")
            synced_const, rel_date = self.sync_constituents_snapshot(
                constituents_df, save_csv=True
            )
            out_paths = self.resolve_output_paths(interval, release_date=rel_date)

            if plans["etf"].action != "skip":
                etf_df = filter_long_df_by_date_col(
                    results.get("etf_vwap"), plans["etf"].fetch_start, plans["etf"].fetch_end
                )
                etf_merged = self.merge_and_save_vwap_csv(
                    etf_df,
                    out_paths["etf_long"],
                    out_paths["etf_wide"],
                    entity_col="ETF",
                    value_col="DailyVWAP",
                    existing_long_path=prev_map.get("etf"),
                )
            elif prev_map.get("etf") and Path(prev_map["etf"]).is_file():
                etf_merged = pd.read_csv(prev_map["etf"])

            if plans["stocks"].action != "skip":
                stocks_df = filter_long_df_by_date_col(
                    results.get("stocks_vwap"),
                    plans["stocks"].fetch_start,
                    plans["stocks"].fetch_end,
                )
                if stocks_df is not None and not stocks_df.empty:
                    stocks_df = stocks_df.copy()
                    stocks_df["ConstituentsReleaseDate"] = rel_date
                stocks_merged = self.merge_and_save_vwap_csv(
                    stocks_df,
                    out_paths["stocks_long"],
                    out_paths["stocks_wide"],
                    entity_col="Ticker",
                    value_col="DailyVWAP",
                    existing_long_path=prev_map.get("stocks"),
                )
            elif prev_map.get("stocks") and Path(prev_map["stocks"]).is_file():
                stocks_merged = pd.read_csv(prev_map["stocks"])

            if include_proxy:
                if plans["proxy"].action != "skip":
                    proxy_df = filter_long_df_by_date_col(
                        results.get("proxy_vwap"),
                        plans["proxy"].fetch_start,
                        plans["proxy"].fetch_end,
                    )
                    if proxy_df is not None and not proxy_df.empty:
                        proxy_df = proxy_df.copy()
                        proxy_df["ConstituentsReleaseDate"] = rel_date
                    proxy_merged = self.merge_and_save_vwap_csv(
                        proxy_df,
                        out_paths["proxy_long"],
                        out_paths["proxy_wide"],
                        entity_col="Index",
                        value_col="ProxyDailyVWAP",
                        existing_long_path=prev_map.get("proxy"),
                    )
                elif prev_map.get("proxy") and Path(prev_map["proxy"]).is_file():
                    proxy_merged = pd.read_csv(prev_map["proxy"])
            else:
                proxy_merged = pd.DataFrame()

            print(
                f"[index_vwap_calculator:{interval}] Saved outputs to {self.config.output_dir}: "
                f"etf={len(etf_merged)} rows, stocks={len(stocks_merged)} rows, proxy={len(proxy_merged)} rows."
            )

        overall_status = (
            "incremental" if any(p.action == "incremental" for p in needed_plans) else "fresh"
        )
        return {
            "status": overall_status,
            "plans": plans,
            "target_statuses": target_statuses,
            "etf_rows": len(etf_merged),
            "stocks_rows": len(stocks_merged),
            "proxy_rows": len(proxy_merged),
        }

    def run(
        self,
        intervals: Optional[Sequence[str]] = None,
        include_raw_proxy: Optional[bool] = None,
        save_csv: bool = True,
    ) -> Dict[str, object]:
        """Inspect each configured output per interval, update missing/existing CSVs without overwriting, and return summary."""
        selected_intervals = list(intervals) if intervals is not None else list(self.config.intervals)
        use_proxy = self.config.include_proxy if include_raw_proxy is None else bool(include_raw_proxy)
        sub_results: Dict[str, object] = {}
        for interval in selected_intervals:
            sub_results[interval] = self._run_subinterval(
                interval=interval,
                include_proxy=use_proxy,
                save_csv=save_csv,
            )
        return sub_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate daily VWAP for major index ETFs, merged top-N stocks, and index proxies."
    )
    parser.add_argument(
        "--intervals",
        nargs="+",
        default=None,
        help="One or more bar intervals to run (e.g., --intervals 1d 5m 15m).",
    )
    parser.add_argument(
        "--interval",
        default="both",
        help="Single interval ('1d', '5m', '15m', '1h', ...) or 'both' (['1d', '5m']). Overridden by --intervals.",
    )
    parser.add_argument(
        "--period-daily",
        default="60d",
        help="Lookback period for daily/multi-day bars when --start-date is omitted (e.g., 60d, 6mo, 1y).",
    )
    parser.add_argument(
        "--period-intraday",
        default="60d",
        help="Lookback period for intraday bars such as 5m/15m/1h (Yahoo Finance 5m max 60d).",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional inclusive start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Optional inclusive end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Number of largest constituents to pull per index (default: 30).",
    )
    parser.add_argument(
        "--normalize-weights",
        action="store_true",
        help="Normalize each index's top-N weights to sum to 1.0 in Part 3 proxy volume.",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Skip Part 3 (raw index proxy VWAP) across all intervals.",
    )
    parser.add_argument(
        "--index-mapping",
        default=None,
        help="Optional path to dedicated index mapping JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for output CSV files (default: outputs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = VWAPConfig(
        index_mapping_path=args.index_mapping,
        top_n=args.top_n,
        period_daily=args.period_daily,
        period_intraday=args.period_intraday,
        start_date=args.start_date,
        end_date=args.end_date,
        normalize_components_weight=args.normalize_weights,
        output_dir=args.output_dir,
    )
    calc = IndexVWAPCalculator(cfg)

    if args.intervals:
        intervals = list(dict.fromkeys(args.intervals))
    elif args.interval == "both":
        intervals = ["1d", "5m"]
    else:
        intervals = [args.interval]

    include_proxy = not args.no_proxy
    all_res = calc.run(intervals=intervals, include_raw_proxy=include_proxy, save_csv=True)
    for interval in intervals:
        res = all_res.get(interval, {})
        print(
            f"{interval} ({res.get('status')}): etf_vwap={res.get('etf_rows', 0)} rows, "
            f"stocks_vwap={res.get('stocks_rows', 0)} rows, "
            f"proxy_vwap={res.get('proxy_rows', 0)} rows"
        )


if __name__ == "__main__":
    main()
