from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


DEFAULT_YFINANCE_SOURCE_CONFIG_PATH = "data_source_tool/yfinance_source_config.json"
VALID_CREATION_MODES = {"cash", "non_cash", "index"}


@dataclass(frozen=True)
class ETFSpec:
    """Metadata specification for one tracked ETF or Yahoo market index symbol."""

    ticker: str
    asset_group: str = "other"
    creation_redemption_mode: str = "non_cash"


def is_non_etf_market_symbol(sym: str) -> bool:
    """True for Yahoo index, futures, or FX symbols (^VIX, GC=F, DX-Y.NYB) rather than US ETFs."""
    return any(ch in str(sym) for ch in ("^", "=", "."))


def parse_etf_mapping(raw_mapping: Any) -> Tuple[ETFSpec, ...]:
    """Parse ETF catalog and cash/non_cash creation-redemption classification from JSON."""
    if raw_mapping is None:
        return ()
    entries = raw_mapping.get("etfs", raw_mapping) if isinstance(raw_mapping, dict) else raw_mapping
    if not isinstance(entries, list):
        raise ValueError("'etf_mapping' JSON must contain an 'etfs' list of objects.")

    specs: List[ETFSpec] = []
    seen: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError(f"ETF mapping entry must be a JSON object, got {type(item).__name__}.")
        ticker = str(item.get("ticker") or "").strip().upper()
        if not ticker:
            raise ValueError(f"ETF mapping entry missing non-empty 'ticker': {item!r}")
        mode = str(item.get("creation_redemption_mode") or "non_cash").strip().lower()
        if mode not in VALID_CREATION_MODES:
            raise ValueError(
                f"ETF {ticker!r} has invalid creation_redemption_mode {mode!r}; expected 'cash', 'non_cash', or 'index'."
            )
        group = str(item.get("asset_group") or "other").strip().lower() or "other"
        if ticker in seen:
            continue
        seen.add(ticker)
        specs.append(ETFSpec(ticker=ticker, asset_group=group, creation_redemption_mode=mode))
    return tuple(specs)


def load_etf_mapping(
    mapping_path: Union[str, Path],
    config_dir: Optional[Path] = None,
) -> Tuple[ETFSpec, ...]:
    """Load ETF catalog & creation/redemption mode classification from an external JSON file."""
    raw_path = Path(mapping_path)
    candidates = [raw_path]
    if config_dir is not None and not raw_path.is_absolute():
        candidates.append(config_dir / raw_path)
    if not raw_path.is_absolute():
        candidates.append(Path(__file__).resolve().parent / raw_path)

    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(f"ETF mapping JSON file not found: {mapping_path!r}")
    with resolved.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_etf_mapping(payload)


@dataclass
class YFinanceSourceConfig:
    """Static transport, batching, timezone, and raw-persistence config for Yahoo Finance pulls."""

    download_batch_size: int = 60
    period_daily: str = "60d"
    period_intraday: str = "60d"
    market_tz: str = "America/New_York"
    request_timeout: int = 20
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
    raw_output_dir: str = str(Path("inputs") / "data")
    ohlcv_filename_template: str = "yfinance_ohlcv_{ticker}_{interval}.csv"
    price_volume_filename_template: str = "yfinance_pv_{ticker}.csv"
    index_filename_template: str = "yfinance_index_{ticker}.csv"
    shares_filename_template: str = "yfinance_shares_{ticker}.csv"
    include_shares_history: bool = False
    config_path: Optional[str] = field(default=None, repr=False)


def _safe_ticker_token(ticker: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(ticker).strip().upper())
    return cleaned or "UNKNOWN"


def extract_trading_dates(
    index: pd.DatetimeIndex, market_tz: str = "America/New_York"
) -> pd.Series:
    """Map bar timestamps to exchange-local calendar dates."""
    dt_idx = pd.to_datetime(index)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert(market_tz)
    return pd.Series(dt_idx.date, index=index)


def load_yfinance_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> YFinanceSourceConfig:
    """Load Yahoo Finance source configuration from JSON and apply optional overrides."""
    defaults = YFinanceSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"yfinance source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_YFINANCE_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "yfinance_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"yfinance config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = YFinanceSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class YFinanceDataSource:
    """Unified Yahoo Finance data puller managing direct flat CSVs under inputs/data/."""

    def __init__(self, config: Optional[YFinanceSourceConfig] = None):
        self.config = config or load_yfinance_source_config()

    @staticmethod
    def _is_intraday(interval: str) -> bool:
        return interval in {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}

    def _resolve_period(self, interval: str) -> str:
        if self._is_intraday(interval):
            return self.config.period_intraday
        return self.config.period_daily

    def _batch_download(
        self,
        tickers: List[str],
        interval: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        auto_adjust: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Run batched yf.download(...) and return per-ticker raw DataFrames."""
        if yf is None:
            raise ImportError("Install `yfinance` (`pip install yfinance`) for market data.")

        unique_tickers = list(dict.fromkeys(t for t in tickers if str(t).strip()))
        if not unique_tickers:
            return {}

        dl_kwargs: Dict[str, object] = {
            "interval": interval,
            "auto_adjust": auto_adjust,
            "progress": False,
            "group_by": "ticker",
            "threads": True,
        }
        start_bound = pd.Timestamp(start_date).date() if start_date else None
        end_bound = pd.Timestamp(end_date).date() if end_date else dt.date.today()

        if start_date and not self._is_intraday(interval):
            dl_kwargs["start"] = start_date
            end_exclusive = pd.Timestamp(end_bound) + pd.Timedelta(days=1)
            dl_kwargs["end"] = end_exclusive.strftime("%Y-%m-%d")
        else:
            dl_kwargs["period"] = self._resolve_period(interval)

        def _filter_by_date(frame: pd.DataFrame) -> pd.DataFrame:
            if frame.empty:
                return frame
            bar_dates = extract_trading_dates(frame.index, market_tz=self.config.market_tz)
            mask = bar_dates <= end_bound
            if start_bound is not None:
                mask &= bar_dates >= start_bound
            return frame.loc[mask]

        results: Dict[str, pd.DataFrame] = {}
        batch_size = max(1, int(self.config.download_batch_size))
        for i in range(0, len(unique_tickers), batch_size):
            batch = unique_tickers[i : i + batch_size]
            raw = yf.download(tickers=batch, **dl_kwargs)
            if raw is None or raw.empty:
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                level0 = set(raw.columns.get_level_values(0))
                for sym in batch:
                    if sym in level0:
                        sub = _filter_by_date(raw[sym].dropna(how="all"))
                        if not sub.empty:
                            results[sym] = sub
            else:
                sub = _filter_by_date(raw.dropna(how="all"))
                if not sub.empty and len(batch) == 1:
                    results[batch[0]] = sub
        return results

    def _raw_path(self, template: str, ticker: str, **fmt_kwargs: Any) -> Path:
        return Path(self.config.raw_output_dir) / template.format(
            ticker=_safe_ticker_token(ticker), **fmt_kwargs
        )

    @staticmethod
    def _load_existing_ts_csv(path: Path, is_intraday: bool = False) -> pd.DataFrame:
        if not path.is_file():
            return pd.DataFrame()
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index, utc=is_intraday)
            if not is_intraday:
                df.index = df.index.tz_localize(None).normalize()
            return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _save_ts_csv(
        existing: pd.DataFrame,
        incoming: pd.DataFrame,
        path: Path,
        is_intraday: bool = False,
    ) -> pd.DataFrame:
        frames = [f for f in (existing, incoming) if f is not None and not f.empty]
        if not frames:
            return pd.DataFrame()
        merged = pd.concat(frames, axis=0)
        merged.index = pd.to_datetime(merged.index, utc=is_intraday)
        if not is_intraday:
            merged.index = merged.index.tz_localize(None).normalize()
        merged.index.name = "Date"
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path, index_label="Date")
        return merged

    def _download_with_gap_fill(
        self,
        tickers: List[str],
        path_builder: Any,
        interval: str,
        start_date: Optional[str],
        end_date: Optional[str],
        auto_adjust: bool,
        is_intraday: bool = False,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        Inspect per-ticker raw CSVs and download only missing or forward-gap bars.

        When a ticker already has cached data up to ex_max, start_date is ignored and only
        (ex_max + 1d .. end_date) is requested. Missing tickers fetch from start_date .. end_date.
        """
        eff_end = end_date or dt.date.today().strftime("%Y-%m-%d")
        eff_end_date = pd.Timestamp(eff_end).date()

        existing_map: Dict[str, pd.DataFrame] = {}
        missing_tickers: List[str] = []
        stale_next_dates: Dict[str, dt.date] = {}

        for sym in tickers:
            ex = self._load_existing_ts_csv(path_builder(sym), is_intraday=is_intraday)
            existing_map[sym] = ex
            if ex.empty:
                missing_tickers.append(sym)
                continue
            ex_dates = extract_trading_dates(ex.index, market_tz=self.config.market_tz)
            if ex_dates.empty:
                missing_tickers.append(sym)
                continue
            ex_max = max(ex_dates)
            if eff_end_date > ex_max:
                stale_next_dates[sym] = ex_max + dt.timedelta(days=1)

        fetched_map: Dict[str, pd.DataFrame] = {}
        if missing_tickers:
            fetched_map.update(
                self._batch_download(
                    missing_tickers,
                    interval=interval,
                    start_date=start_date,
                    end_date=eff_end,
                    auto_adjust=auto_adjust,
                )
            )
        if stale_next_dates:
            stale_start = min(stale_next_dates.values()).strftime("%Y-%m-%d")
            fetched_map.update(
                self._batch_download(
                    list(stale_next_dates.keys()),
                    interval=interval,
                    start_date=stale_start,
                    end_date=eff_end,
                    auto_adjust=auto_adjust,
                )
            )
        return existing_map, fetched_map

    def download_ohlcv_bars(
        self,
        tickers: Iterable[str],
        interval: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        auto_adjust: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """Download OHLCV bars in batches and update/create flat raw CSVs under inputs/data/."""
        unique_tickers = list(dict.fromkeys(t for t in tickers if str(t).strip()))
        if not unique_tickers:
            return {}

        is_intraday = self._is_intraday(interval)
        path_fn = lambda sym: self._raw_path(
            self.config.ohlcv_filename_template, sym, interval=interval
        )
        existing_map, fetched_map = self._download_with_gap_fill(
            unique_tickers,
            path_fn,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            auto_adjust=auto_adjust,
            is_intraday=is_intraday,
        )

        out: Dict[str, pd.DataFrame] = {}
        start_bound = pd.Timestamp(start_date).date() if start_date else None
        end_bound = pd.Timestamp(end_date).date() if end_date else dt.date.today()

        for sym in unique_tickers:
            ex = existing_map.get(sym, pd.DataFrame())
            inc = fetched_map.get(sym, pd.DataFrame())
            if not inc.empty:
                merged = self._save_ts_csv(ex, inc, path_fn(sym), is_intraday=is_intraday)
            else:
                merged = ex
            if merged.empty:
                continue
            bar_dates = extract_trading_dates(merged.index, market_tz=self.config.market_tz)
            mask = bar_dates <= end_bound
            if start_bound is not None:
                mask &= bar_dates >= start_bound
            sliced = merged.loc[mask]
            if not sliced.empty:
                out[sym] = sliced
        return out

    def download_price_and_volume(
        self,
        tickers: Iterable[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        auto_adjust: bool = True,
        etf_modes: Optional[Dict[str, str]] = None,
        include_shares: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Download ETF Close/Volume (and optional Yahoo shares history) and save flat per-ticker raw CSVs.

        Writes `creation_redemption_mode` ('cash', 'non_cash', or 'index') into each raw CSV under inputs/data/.
        """
        unique_tickers = list(dict.fromkeys(t for t in tickers if str(t).strip()))
        if not unique_tickers:
            return {"close": pd.DataFrame(), "volume": pd.DataFrame(), "shares": pd.DataFrame(), "modes": {}}

        modes = {str(k).upper(): str(v) for k, v in (etf_modes or {}).items()}
        eff_end = end_date or dt.date.today().strftime("%Y-%m-%d")

        path_fn = lambda sym: self._raw_path(self.config.price_volume_filename_template, sym)
        existing_map, fetched_map = self._download_with_gap_fill(
            unique_tickers,
            path_fn,
            interval="1d",
            start_date=start_date,
            end_date=eff_end,
            auto_adjust=auto_adjust,
            is_intraday=False,
        )

        close_cols: Dict[str, pd.Series] = {}
        vol_cols: Dict[str, pd.Series] = {}
        start_bound = pd.Timestamp(start_date).date() if start_date else None
        end_bound = pd.Timestamp(eff_end).date()

        for sym in unique_tickers:
            ex = existing_map.get(sym, pd.DataFrame())
            raw_sym = fetched_map.get(sym, pd.DataFrame())
            inc = pd.DataFrame()
            if not raw_sym.empty:
                inc_dict: Dict[str, Any] = {}
                if "Close" in raw_sym:
                    inc_dict["Close"] = pd.to_numeric(raw_sym["Close"], errors="coerce")
                if "Volume" in raw_sym:
                    inc_dict["Volume"] = pd.to_numeric(raw_sym["Volume"], errors="coerce")
                if inc_dict:
                    inc = pd.DataFrame(inc_dict, index=raw_sym.index)
                    default_mode = "index" if is_non_etf_market_symbol(sym) else "non_cash"
                    inc["creation_redemption_mode"] = modes.get(sym.upper(), default_mode)

            if not inc.empty:
                merged = self._save_ts_csv(ex, inc, path_fn(sym), is_intraday=False)
                if "creation_redemption_mode" in merged.columns:
                    default_mode = "index" if is_non_etf_market_symbol(sym) else "non_cash"
                    merged["creation_redemption_mode"] = modes.get(sym.upper(), default_mode)
                    merged.to_csv(path_fn(sym), index_label="Date")
            else:
                merged = ex

            if merged.empty:
                continue
            d_vals = pd.to_datetime(merged.index).date
            mask = d_vals <= end_bound
            if start_bound is not None:
                mask &= d_vals >= start_bound
            sliced = merged.loc[mask]
            if sliced.empty:
                continue
            if "Close" in sliced.columns:
                close_cols[sym] = pd.to_numeric(sliced["Close"], errors="coerce")
            if "Volume" in sliced.columns:
                vol_cols[sym] = pd.to_numeric(sliced["Volume"], errors="coerce")

        close_df = pd.DataFrame(close_cols).sort_index() if close_cols else pd.DataFrame()
        volume_df = (
            pd.DataFrame(vol_cols).reindex(close_df.index)
            if (vol_cols and not close_df.empty)
            else pd.DataFrame(index=close_df.index)
        )

        want_shares = (
            self.config.include_shares_history if include_shares is None else bool(include_shares)
        )
        shares_df = pd.DataFrame(index=close_df.index)
        if want_shares and yf is not None and not close_df.empty:
            yf_end = (pd.Timestamp(eff_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            for sym in unique_tickers:
                if modes.get(sym.upper()) == "index" or is_non_etf_market_symbol(sym):
                    continue
                sh_path = self._raw_path(self.config.shares_filename_template, sym)
                ex_sh = self._load_existing_ts_csv(sh_path, is_intraday=False)
                inc_sh = pd.DataFrame()
                sh_start = start_date
                should_pull_sh = True
                if not ex_sh.empty:
                    ex_sh_max = pd.to_datetime(ex_sh.index).max().date()
                    if ex_sh_max >= end_bound:
                        should_pull_sh = False
                    else:
                        sh_start = (ex_sh_max + dt.timedelta(days=1)).strftime("%Y-%m-%d")
                if should_pull_sh:
                    try:
                        tk = yf.Ticker(sym)
                        sh_hist = tk.get_shares_full(start=sh_start, end=yf_end)
                        if sh_hist is not None and not sh_hist.empty:
                            s_series = pd.to_numeric(sh_hist, errors="coerce")
                            s_series.index = pd.to_datetime(s_series.index).tz_localize(None).normalize()
                            s_series = s_series[~s_series.index.duplicated(keep="last")].sort_index()
                            inc_sh = pd.DataFrame(
                                {
                                    "shares_outstanding": s_series,
                                    "creation_redemption_mode": modes.get(sym.upper(), "non_cash"),
                                }
                            )
                    except Exception:
                        pass
                merged_sh = self._save_ts_csv(ex_sh, inc_sh, sh_path, is_intraday=False) if not inc_sh.empty else ex_sh
                if not merged_sh.empty and "shares_outstanding" in merged_sh.columns:
                    shares_df[sym] = pd.to_numeric(merged_sh["shares_outstanding"], errors="coerce").reindex(
                        close_df.index
                    ).ffill()

        return {
            "close": close_df,
            "volume": volume_df,
            "shares": shares_df,
            "modes": {
                sym: modes.get(sym.upper(), "index" if is_non_etf_market_symbol(sym) else "non_cash")
                for sym in unique_tickers
            },
        }

    def download_index(
        self,
        tickers: Iterable[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        auto_adjust: bool = True,
    ) -> pd.DataFrame:
        """
        Unified index close downloader covering both volatility indexes (^VIX, ^VIX3M) and non-vol indexes.

        Persists/updates flat per-ticker raw CSVs under inputs/data/ and returns Date-indexed Close DataFrame.
        """
        unique_tickers = list(dict.fromkeys(t for t in tickers if str(t).strip()))
        if not unique_tickers:
            return pd.DataFrame()

        eff_end = end_date or dt.date.today().strftime("%Y-%m-%d")
        path_fn = lambda sym: self._raw_path(self.config.index_filename_template, sym)
        existing_map, fetched_map = self._download_with_gap_fill(
            unique_tickers,
            path_fn,
            interval="1d",
            start_date=start_date,
            end_date=eff_end,
            auto_adjust=auto_adjust,
            is_intraday=False,
        )

        close_cols: Dict[str, pd.Series] = {}
        start_bound = pd.Timestamp(start_date).date() if start_date else None
        end_bound = pd.Timestamp(eff_end).date()

        for sym in unique_tickers:
            ex = existing_map.get(sym, pd.DataFrame())
            raw_sym = fetched_map.get(sym, pd.DataFrame())
            inc = pd.DataFrame()
            if not raw_sym.empty and "Close" in raw_sym:
                inc = pd.DataFrame(
                    {"Close": pd.to_numeric(raw_sym["Close"], errors="coerce")},
                    index=raw_sym.index,
                )
            merged = self._save_ts_csv(ex, inc, path_fn(sym), is_intraday=False) if not inc.empty else ex
            if merged.empty or "Close" not in merged.columns:
                continue
            d_vals = pd.to_datetime(merged.index).date
            mask = d_vals <= end_bound
            if start_bound is not None:
                mask &= d_vals >= start_bound
            sliced = merged.loc[mask]
            if not sliced.empty:
                close_cols[sym] = pd.to_numeric(sliced["Close"], errors="coerce")

        if not close_cols:
            return pd.DataFrame()
        return pd.DataFrame(close_cols).sort_index()
