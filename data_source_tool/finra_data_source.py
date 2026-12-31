from __future__ import annotations

import datetime as dt
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
from urllib.parse import urljoin

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None


DEFAULT_FINRA_SOURCE_CONFIG_PATH = "data_source_tool/finra_source_config.json"


@dataclass
class FINRASourceConfig:
    """Static transport, endpoint, and raw-persistence config for FINRA pulls."""

    finra_url: str = ""
    finra_known_workbook_url: str = ""
    finra_local_fallback: Optional[str] = None
    finra_margin_raw_path: str = str(Path("inputs") / "data" / "finra_margin_raw.csv")
    finra_short_url_template: str = ""
    finra_short_output_dir: str = str(Path("inputs") / "data")
    finra_short_market_filename: str = "finra_short_MARKET.csv"
    finra_short_ticker_template: str = "finra_short_{ticker}.csv"
    finra_short_max_workers: int = 12
    finra_short_timeout: int = 15
    finra_short_retries: int = 1
    http_timeout: int = 20
    http_retries: int = 2
    http_backoff_sec: float = 0.8
    user_agent: str = "Mozilla/5.0 (compatible; RetailFlowMonitor/1.0)"
    config_path: Optional[str] = field(default=None, repr=False)


def _safe_ticker_token(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(ticker).strip().upper()).strip("_")


def load_finra_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> FINRASourceConfig:
    """Load FINRA source configuration from JSON and apply optional overrides."""
    defaults = FINRASourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"FINRA source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_FINRA_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "finra_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"FINRA config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = FINRASourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class FINRADataSource:
    """Standalone FINRA Margin Statistics & Reg SHO Daily Short Volume puller."""

    def __init__(self, config: Optional[FINRASourceConfig] = None):
        self.config = config or load_finra_source_config()

    @staticmethod
    def _clean_num(val: object) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        s = re.sub(r"[,$\s]", "", str(val))
        if s in {"", "-", "--", "N/A", "NA", "nan", "None"}:
            return np.nan
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        try:
            return float(s)
        except ValueError:
            return np.nan

    def _http_get(
        self,
        url: str,
        timeout: Optional[int] = None,
        quiet_404: bool = False,
        retries: Optional[int] = None,
    ) -> Optional[bytes]:
        if requests is None:
            return None
        eff_timeout = self.config.http_timeout if timeout is None else timeout
        eff_retries = self.config.http_retries if retries is None else retries
        backoff = self.config.http_backoff_sec
        last_exc: Optional[Exception] = None
        for attempt in range(eff_retries + 1):
            try:
                resp = requests.get(
                    url,
                    headers={"User-Agent": self.config.user_agent, "Accept": "*/*"},
                    timeout=eff_timeout,
                )
                if resp.status_code in {429, 502, 503, 504} and attempt < eff_retries:
                    time.sleep(backoff * (2 ** attempt))
                    continue
                resp.raise_for_status()
                return resp.content
            except Exception as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 404:
                    break
                if attempt < eff_retries:
                    time.sleep(backoff * (2 ** attempt))
                    continue
        status = getattr(getattr(last_exc, "response", None), "status_code", None)
        if not (quiet_404 and status == 404):
            print(f"[WARN] FINRA GET failed for {url}: {last_exc}")
        return None

    @staticmethod
    def _read_table_bytes(blob: bytes) -> Optional[pd.DataFrame]:
        for reader in [
            lambda b: pd.read_excel(io.BytesIO(b)),
            lambda b: pd.read_html(io.BytesIO(b))[0],
            lambda b: pd.read_csv(io.BytesIO(b)),
        ]:
            try:
                df = reader(blob)
                if df is not None and not df.empty:
                    return df
            except Exception:
                continue
        return None

    def _discover_finra_workbook_urls(self, page_html: bytes) -> List[str]:
        text = page_html.decode("utf-8", errors="ignore")
        hrefs = re.findall(
            r'href=["\']([^"\']*margin-statistics[^"\']*\.(?:xlsx?|csv))["\']',
            text,
            flags=re.IGNORECASE,
        )
        urls: List[str] = []
        for href in hrefs:
            full = urljoin(self.config.finra_url, href)
            if full not in urls:
                urls.append(full)
        return urls

    @staticmethod
    def _parse_finra_period(series: pd.Series) -> pd.Series:
        s = series.astype(str).str.strip()
        parsed = pd.to_datetime(s, format="%Y-%m", errors="coerce")
        for fmt in ("%b-%y", "%b-%Y", "%Y-%m-%d"):
            mask = parsed.isna()
            if not mask.any():
                break
            parsed = parsed.fillna(pd.to_datetime(s[mask], format=fmt, errors="coerce"))
        mask = parsed.isna()
        if mask.any():
            parsed = parsed.fillna(pd.to_datetime(s[mask], format="mixed", errors="coerce"))
        return parsed

    def fetch_margin_raw(self) -> pd.DataFrame:
        """Fetch FINRA monthly margin statistics and persist/update raw CSV directly under inputs/data."""
        raw_df: Optional[pd.DataFrame] = None
        page_content = self._http_get(self.config.finra_url)

        candidate_urls: List[str] = []
        if page_content:
            candidate_urls.extend(self._discover_finra_workbook_urls(page_content))
        if self.config.finra_known_workbook_url and self.config.finra_known_workbook_url not in candidate_urls:
            candidate_urls.append(self.config.finra_known_workbook_url)

        for url in candidate_urls:
            blob = self._http_get(url)
            if blob:
                parsed = self._read_table_bytes(blob)
                if parsed is not None and not parsed.empty:
                    raw_df = parsed
                    print(f"[INFO] Loaded FINRA margin data from {url}")
                    break

        if (raw_df is None or raw_df.empty) and page_content:
            try:
                tables = pd.read_html(io.BytesIO(page_content))
                if tables:
                    raw_df = max(tables, key=lambda t: t.shape[0] * t.shape[1])
            except Exception as exc:
                print(f"[WARN] Could not parse FINRA HTML tables: {exc}")

        if (raw_df is None or raw_df.empty) and self.config.finra_local_fallback:
            p = Path(self.config.finra_local_fallback)
            if p.exists():
                raw_df = self._read_table_bytes(p.read_bytes())

        raw_path = Path(self.config.finra_margin_raw_path)
        existing_df = pd.DataFrame()
        if raw_path.is_file():
            try:
                existing_df = pd.read_csv(raw_path, index_col="date", parse_dates=True)
                existing_df.index = pd.to_datetime(existing_df.index).tz_localize(None)
            except Exception:
                existing_df = pd.DataFrame()

        if raw_df is None or raw_df.empty:
            if not existing_df.empty:
                print(f"[INFO] Using existing FINRA raw margin cache ({len(existing_df)} rows)")
                return existing_df.sort_index()
            print("[WARN] FINRA margin table empty or unavailable.")
            return pd.DataFrame()

        df = raw_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                " ".join(
                    [
                        str(x)
                        for x in tup
                        if str(x) != "nan" and not str(x).startswith("Unnamed")
                    ]
                ).strip()
                for tup in df.columns
            ]

        rename_map: Dict[Any, str] = {}
        for col in df.columns:
            c_low = str(col).strip().lower()
            if any(k in c_low for k in ["month", "year", "date", "period"]):
                rename_map[col] = "period"
            elif "debit" in c_low:
                rename_map[col] = "margin_debit"
            elif "cash" in c_low and "credit" in c_low:
                rename_map[col] = "free_credit_cash"
            elif "margin" in c_low and "credit" in c_low:
                rename_map[col] = "free_credit_margin"

        df = df.rename(columns=rename_map)
        if "period" not in df.columns:
            df = df.rename(columns={df.columns[0]: "period"})

        parsed_dt = self._parse_finra_period(df["period"])
        df["date"] = parsed_dt + pd.offsets.MonthEnd(0)
        df = df.dropna(subset=["date"]).set_index("date").sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[~df.index.duplicated(keep="last")]

        for col in ["margin_debit", "free_credit_cash", "free_credit_margin"]:
            if col in df.columns:
                df[col] = df[col].map(self._clean_num)

        keep_cols = [c for c in ["period", "margin_debit", "free_credit_cash", "free_credit_margin"] if c in df.columns]
        new_raw = df[keep_cols].copy()

        if not existing_df.empty:
            combined = pd.concat([existing_df, new_raw], axis=0).sort_index()
            combined = combined[~combined.index.duplicated(keep="last")]
        else:
            combined = new_raw

        raw_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(raw_path, index_label="date")
        return combined

    def _market_file_path(self) -> Path:
        return Path(self.config.finra_short_output_dir) / self.config.finra_short_market_filename

    def _ticker_file_path(self, ticker: str) -> Path:
        safe = _safe_ticker_token(ticker)
        return Path(self.config.finra_short_output_dir) / self.config.finra_short_ticker_template.format(
            ticker=safe
        )

    @staticmethod
    def _load_date_csv(path: Path) -> pd.DataFrame:
        if not path.is_file():
            return pd.DataFrame()
        try:
            df = pd.read_csv(path, index_col="date", parse_dates=True)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.index.name = "date"
            return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _save_date_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
        out = df.copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        out.index.name = "date"
        out = out[~out.index.duplicated(keep="last")].sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index_label="date")
        return out

    def _download_short_day(
        self, day: pd.Timestamp, target_tickers: Set[str]
    ) -> Optional[Tuple[pd.Timestamp, Dict[str, float], Dict[str, Dict[str, float]]]]:
        ymd = day.strftime("%Y%m%d")
        url = self.config.finra_short_url_template.format(ymd=ymd)
        blob = self._http_get(
            url,
            timeout=self.config.finra_short_timeout,
            quiet_404=True,
            retries=self.config.finra_short_retries,
        )
        if not blob:
            return None
        try:
            df = pd.read_csv(
                io.BytesIO(blob),
                sep="|",
                usecols=["Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume"],
                dtype={"Symbol": str},
                on_bad_lines="skip",
            )
        except Exception:
            return None
        if df.empty:
            return None

        for col in ["ShortVolume", "ShortExemptVolume", "TotalVolume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        tot_vol = float(df["TotalVolume"].sum())
        short_vol = float(df["ShortVolume"].sum())
        exempt_vol = float(df["ShortExemptVolume"].sum())
        if tot_vol <= 0:
            return None

        mkt_row = {
            "mkt_total_vol": tot_vol,
            "mkt_short_vol": short_vol,
            "mkt_exempt_vol": exempt_vol,
            "mkt_ratio": short_vol / tot_vol,
            "mkt_exempt_ratio": exempt_vol / tot_vol,
        }

        sub = (
            df[df["Symbol"].isin(target_tickers)]
            .groupby("Symbol", as_index=True)[["ShortVolume", "ShortExemptVolume", "TotalVolume"]]
            .sum()
        )
        ticker_rows: Dict[str, Dict[str, float]] = {}
        for sym in target_tickers:
            if sym in sub.index and sub.loc[sym, "TotalVolume"] > 0:
                sv = float(sub.loc[sym, "ShortVolume"])
                ev = float(sub.loc[sym, "ShortExemptVolume"])
                tv = float(sub.loc[sym, "TotalVolume"])
                ticker_rows[sym] = {
                    "short_vol": sv,
                    "short_exempt_vol": ev,
                    "total_vol": tv,
                    "ratio": sv / tv,
                }
        return day, mkt_row, ticker_rows

    def fetch_short_volume_raw(
        self,
        trading_dates: Iterable[pd.Timestamp],
        target_tickers: Iterable[str],
    ) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Pull FINRA Reg SHO daily short-sale volumes per ticker directly into flat CSVs under inputs/data/.

        Checks each file independently: updates existing files for missing dates, creates new files otherwise.
        """
        norm_tickers = sorted({str(t).strip().upper() for t in target_tickers if str(t).strip()})
        target_set = set(norm_tickers)

        today_norm = pd.Timestamp.now().tz_localize(None).normalize()
        req_dates = sorted(
            {
                pd.Timestamp(d).tz_localize(None).normalize()
                for d in trading_dates
                if pd.Timestamp(d).tz_localize(None).normalize() <= today_norm
            }
        )
        if not req_dates:
            return pd.DataFrame(), {}

        mkt_path = self._market_file_path()
        mkt_existing = self._load_date_csv(mkt_path)
        ticker_existing: Dict[str, pd.DataFrame] = {
            sym: self._load_date_csv(self._ticker_file_path(sym)) for sym in norm_tickers
        }

        needed_dates: Set[pd.Timestamp] = set()
        max_req_date = req_dates[-1]
        if mkt_existing.empty:
            needed_dates.update(req_dates)
        else:
            mkt_max = mkt_existing.index.max()
            if max_req_date > mkt_max:
                needed_dates.update(
                    d for d in pd.bdate_range(mkt_max + pd.Timedelta(days=1), max_req_date)
                )
                needed_dates.update(d for d in req_dates if d > mkt_max)
        for sym in norm_tickers:
            t_df = ticker_existing[sym]
            if t_df.empty:
                needed_dates.update(req_dates)
            else:
                t_max = t_df.index.max()
                if max_req_date > t_max:
                    needed_dates.update(
                        d for d in pd.bdate_range(t_max + pd.Timedelta(days=1), max_req_date)
                    )
                    needed_dates.update(d for d in req_dates if d > t_max)

        if needed_dates and requests is not None:
            new_mkt_rows: Dict[pd.Timestamp, Dict[str, float]] = {}
            new_ticker_rows: Dict[str, Dict[pd.Timestamp, Dict[str, float]]] = {
                sym: {} for sym in norm_tickers
            }
            sorted_needed = sorted(needed_dates)
            with ThreadPoolExecutor(max_workers=max(1, self.config.finra_short_max_workers)) as pool:
                futures = {
                    pool.submit(self._download_short_day, d, target_set): d
                    for d in sorted_needed
                }
                for fut in as_completed(futures):
                    res = fut.result()
                    if res is None:
                        continue
                    day_ts, mkt_row, t_map = res
                    if day_ts not in mkt_existing.index:
                        new_mkt_rows[day_ts] = mkt_row
                    for sym, vals in t_map.items():
                        if day_ts not in ticker_existing[sym].index:
                            new_ticker_rows[sym][day_ts] = vals

            if new_mkt_rows:
                add_mkt = pd.DataFrame.from_dict(new_mkt_rows, orient="index")
                combined_mkt = pd.concat([mkt_existing, add_mkt], axis=0) if not mkt_existing.empty else add_mkt
                mkt_existing = self._save_date_csv(combined_mkt, mkt_path)
                print(f"[INFO] Updated FINRA market short cache ({len(new_mkt_rows)} new days) -> {mkt_path}")

            updated_tickers = 0
            created_tickers = 0
            for sym in norm_tickers:
                rows_map = new_ticker_rows.get(sym)
                if not rows_map:
                    continue
                t_path = self._ticker_file_path(sym)
                existed = t_path.is_file()
                add_df = pd.DataFrame.from_dict(rows_map, orient="index")
                base_df = ticker_existing[sym]
                combined = pd.concat([base_df, add_df], axis=0) if not base_df.empty else add_df
                ticker_existing[sym] = self._save_date_csv(combined, t_path)
                if existed:
                    updated_tickers += 1
                else:
                    created_tickers += 1
            if updated_tickers or created_tickers:
                print(
                    f"[INFO] FINRA Reg SHO per-ticker raw CSVs: {created_tickers} created, {updated_tickers} updated in {self.config.finra_short_output_dir}"
                )
        else:
            print(f"[INFO] Loaded FINRA Reg SHO short volume from per-ticker raw files ({len(norm_tickers)} tickers)")

        req_idx = pd.DatetimeIndex(req_dates, name="date")
        mkt_out = mkt_existing.loc[mkt_existing.index.isin(req_idx)].sort_index() if not mkt_existing.empty else pd.DataFrame()
        tickers_out = {
            sym: (df.loc[df.index.isin(req_idx)].sort_index() if not df.empty else df)
            for sym, df in ticker_existing.items()
        }
        return mkt_out, tickers_out
