from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests


DEFAULT_HOLDINGS_SOURCE_CONFIG_PATH = "data_source_tool/holdings_source_config.json"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class IndexSpec:
    """Specification for a market index, its raw Yahoo symbol, tracking ETFs, and holdings source."""

    name: str
    raw_ticker: str
    etfs: Tuple[str, ...]
    holdings_source: str


@dataclass
class HoldingsSourceConfig:
    """Static transport, endpoint URLs, and raw-persistence config for index/ETF holdings & Rule 6c-11."""

    holdings_urls: Dict[str, str] = field(default_factory=dict)
    rule_6c11_sources: Dict[str, str] = field(default_factory=dict)
    request_timeout: int = 20
    user_agent: str = DEFAULT_USER_AGENT
    impersonate: str = "chrome"
    ssga_skiprows: int = 4
    raw_output_dir: str = str(Path("inputs") / "data")
    holdings_filename_template: str = "holdings_{index}_{date}.csv"
    rule_6c11_filename_template: str = "rule_6c11_{ticker}.csv"
    config_path: Optional[str] = field(default=None, repr=False)


def normalize_yf_ticker(symbol: str) -> str:
    """Convert exchange/issuer ticker format (e.g., 'BRK.B', 'MOG A') to Yahoo Finance format."""
    cleaned = str(symbol).strip().upper()
    return cleaned.replace(".", "-").replace(" ", "-")


def parse_index_specs(raw_specs: Any) -> Tuple[IndexSpec, ...]:
    """Parse index specification entries from JSON list/dict into IndexSpec tuples."""
    if raw_specs is None:
        return ()
    entries = raw_specs.get("indexes", raw_specs) if isinstance(raw_specs, dict) else raw_specs
    if not isinstance(entries, list):
        raise ValueError("'index_specs' / index mapping JSON must be a list of index objects.")

    specs: List[IndexSpec] = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError(f"Index spec entry must be a JSON object, got {type(item).__name__}.")
        name = str(item.get("name") or "").strip()
        raw_ticker = str(item.get("raw_ticker") or "").strip()
        holdings_source = str(item.get("holdings_source") or "").strip()
        etfs_raw = item.get("etfs") or []
        if isinstance(etfs_raw, str):
            etfs_raw = [etfs_raw]
        etfs = tuple(str(e).strip().upper() for e in etfs_raw if str(e).strip())
        if not name or not raw_ticker or not holdings_source or not etfs:
            raise ValueError(
                f"Index spec requires non-empty 'name', 'raw_ticker', 'etfs', and 'holdings_source': {item!r}"
            )
        specs.append(
            IndexSpec(
                name=name,
                raw_ticker=raw_ticker,
                etfs=etfs,
                holdings_source=holdings_source,
            )
        )
    return tuple(specs)


def load_index_mapping(
    mapping_path: Union[str, Path],
    config_dir: Optional[Path] = None,
) -> Tuple[IndexSpec, ...]:
    """Load index mapping specifications from a dedicated JSON file."""
    raw_path = Path(mapping_path)
    candidates = [raw_path]
    if config_dir is not None and not raw_path.is_absolute():
        candidates.append(config_dir / raw_path)
    if not raw_path.is_absolute():
        candidates.append(Path(__file__).resolve().parent / raw_path)

    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(f"Index mapping JSON file not found: {mapping_path!r}")
    with resolved.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_index_specs(payload)


def load_holdings_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> HoldingsSourceConfig:
    """Load holdings & Rule 6c-11 source config from JSON and apply optional overrides."""
    defaults = HoldingsSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"Holdings source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_HOLDINGS_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "holdings_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"Holdings config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is None or not hasattr(defaults, k):
                continue
            if k in {"holdings_urls", "rule_6c11_sources"} and isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k] = {**data[k], **v}
            else:
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = HoldingsSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


def parse_ishares_holdings_csv(text: str, source_url: str = "") -> pd.DataFrame:
    """
    Robustly locate the tabular holdings header and rows in an iShares CSV download.

    Uses csv.reader without fixed line-slice caps so BOMs, quoted headers, variable disclaimers,
    and trailing footnotes are handled cleanly.
    """
    clean_text = text.lstrip("\ufeff")
    lines = clean_text.splitlines()
    parsed_rows = list(csv.reader(lines))

    header_idx: Optional[int] = None
    for idx, row in enumerate(parsed_rows):
        cells = [c.strip().lower() for c in row]
        if len(cells) < 3:
            continue
        has_ticker = "ticker" in cells
        has_weight = any("weight" in c for c in cells)
        if not (has_ticker and has_weight):
            continue
        # Confirm at least one subsequent non-empty row has tabular shape
        next_non_empty = next(
            (r for r in parsed_rows[idx + 1 :] if any(cell.strip() for cell in r)),
            None,
        )
        if next_non_empty is not None and len(next_non_empty) >= 3:
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(f"Unable to locate holdings table header in iShares CSV ({source_url}).")

    header_cols = [c.strip() for c in parsed_rows[header_idx]]
    n_cols = len(header_cols)
    body_rows: List[List[str]] = []
    for row in parsed_rows[header_idx + 1 :]:
        if not any(cell.strip() for cell in row):
            if body_rows:
                break
            continue
        if len(row) < max(3, n_cols // 2):
            if body_rows:
                break
            continue
        padded = (row + [""] * n_cols)[:n_cols]
        body_rows.append(padded)

    return pd.DataFrame(body_rows, columns=header_cols)


class HoldingsDataSource:
    """Unified fetcher & flat raw-CSV manager for Index/ETF composition and Rule 6c-11 shares."""

    def __init__(self, config: Optional[HoldingsSourceConfig] = None):
        self.config = config or load_holdings_source_config()
        self.headers = {"User-Agent": self.config.user_agent}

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

    def _http_get(self, url: str, extra_headers: Optional[Dict[str, str]] = None) -> Any:
        headers = {**self.headers, **(extra_headers or {})}
        try:
            resp = requests.get(
                url, headers=headers, timeout=self.config.request_timeout, allow_redirects=True
            )
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            try:
                from curl_cffi import requests as cffi_requests
            except ImportError:
                raise
            resp = cffi_requests.get(
                url,
                headers=headers,
                impersonate=self.config.impersonate,
                timeout=self.config.request_timeout,
            )
            resp.raise_for_status()
            return resp

    def _holdings_path(
        self,
        index_name: str,
        release_date: Optional[str] = None,
    ) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", index_name.strip().upper())
        ymd = (release_date or dt.date.today().strftime("%Y-%m-%d")).replace("-", "")
        return Path(self.config.raw_output_dir) / self.config.holdings_filename_template.format(
            index=safe,
            date=ymd,
            release_date=ymd,
        )

    def _find_latest_holdings_snapshot(
        self,
        index_name: str,
    ) -> Tuple[Optional[Path], Optional[str]]:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", index_name.strip().upper())
        raw_dir = Path(self.config.raw_output_dir)
        if not raw_dir.is_dir():
            return None, None
        tmpl = self.config.holdings_filename_template
        pattern_str = re.escape(tmpl)
        pattern_str = pattern_str.replace(re.escape("{index}"), re.escape(safe))
        pattern_str = pattern_str.replace(re.escape("{date}"), r"(?P<ymd>\d{8})")
        pattern_str = pattern_str.replace(re.escape("{release_date}"), r"(?P<ymd>\d{8})")
        regex = re.compile(f"^{pattern_str}$")

        dated_matches: List[Tuple[str, Path]] = []
        for p in raw_dir.iterdir():
            if not p.is_file():
                continue
            m = regex.match(p.name)
            if m:
                ymd = m.groupdict().get("ymd") or ""
                dated_matches.append((ymd, p))
        if dated_matches:
            dated_matches.sort(key=lambda item: (item[0], item[1].name))
            best_ymd, best_path = dated_matches[-1]
            rel_str = (
                f"{best_ymd[:4]}-{best_ymd[4:6]}-{best_ymd[6:8]}"
                if len(best_ymd) == 8
                else None
            )
            return best_path, rel_str

        legacy_path = raw_dir / f"holdings_{safe}.csv"
        if legacy_path.is_file():
            return legacy_path, None
        return None, None

    @staticmethod
    def _extract_ishares_release_date(csv_text: str) -> Optional[str]:
        for line in csv_text.splitlines()[:15]:
            low = line.lower()
            if "holdings as of" in low or "as of" in low:
                try:
                    row = next(csv.reader([line]))
                except StopIteration:
                    continue
                for cell in row[1:]:
                    parsed = pd.to_datetime(str(cell).strip(), errors="coerce")
                    if pd.notna(parsed):
                        return parsed.strftime("%Y-%m-%d")
        return None

    @staticmethod
    def _extract_ssga_release_date(content: bytes, skiprows: int) -> Optional[str]:
        try:
            head_df = pd.read_excel(io.BytesIO(content), nrows=max(1, skiprows), header=None)
        except Exception:
            return None
        for _, row in head_df.iterrows():
            cells = [str(v).strip() for v in row.tolist() if pd.notna(v)]
            joined = " ".join(cells)
            if "as of" in joined.lower() or "date" in joined.lower():
                for cell in cells:
                    m = re.search(r"([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})", cell)
                    if m:
                        parsed = pd.to_datetime(m.group(1), errors="coerce")
                        if pd.notna(parsed):
                            return parsed.strftime("%Y-%m-%d")
        return None

    @staticmethod
    def constituents_equal(df_a: Optional[pd.DataFrame], df_b: Optional[pd.DataFrame]) -> bool:
        """Compare two constituent snapshot DataFrames ignoring release-date metadata and CSV float noise."""
        if df_a is None or df_b is None or df_a.empty or df_b.empty:
            return False
        key_cols = ["Index", "Rank", "Ticker", "YFTicker", "Name", "WeightPct", "WeightDecimal", "Source"]
        if any(c not in df_a.columns or c not in df_b.columns for c in key_cols):
            return False
        if len(df_a) != len(df_b):
            return False

        a = df_a[key_cols].copy()
        b = df_b[key_cols].copy()
        for col in ("Index", "Ticker", "YFTicker", "Name", "Source"):
            a[col] = a[col].astype(str).str.strip()
            b[col] = b[col].astype(str).str.strip()
        for col in ("Rank", "WeightPct", "WeightDecimal"):
            a[col] = pd.to_numeric(a[col], errors="coerce")
            b[col] = pd.to_numeric(b[col], errors="coerce")

        sort_cols = ["Index", "Rank", "Ticker", "YFTicker"]
        a = a.sort_values(sort_cols).reset_index(drop=True)
        b = b.sort_values(sort_cols).reset_index(drop=True)

        for col in ("Index", "Ticker", "YFTicker", "Name", "Source"):
            if not a[col].equals(b[col]):
                return False
        for col in ("Rank", "WeightPct", "WeightDecimal"):
            if not np.allclose(a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float), rtol=0.0, atol=1e-6, equal_nan=True):
                return False
        return True

    def _rule_6c11_path(self, ticker: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker.strip().upper())
        return Path(self.config.raw_output_dir) / self.config.rule_6c11_filename_template.format(
            ticker=safe
        )

    def _require_holdings_url(self, key: str) -> str:
        url = self.config.holdings_urls.get(key)
        if not url:
            raise ValueError(
                f"Holdings URL for {key!r} must be configured in holdings_source_config.json or holdings_urls."
            )
        return url

    def _fetch_ssga_top_holdings(self, etf: str, index_name: str, top_n: int) -> pd.DataFrame:
        url_tmpl = self._require_holdings_url("ssga")
        url = url_tmpl.format(etf=etf.lower())
        resp = self._http_get(url)

        rel_date = (
            self._extract_ssga_release_date(resp.content, self.config.ssga_skiprows)
            or dt.date.today().strftime("%Y-%m-%d")
        )
        df = pd.read_excel(io.BytesIO(resp.content), skiprows=self.config.ssga_skiprows)
        df = df[df["Ticker"].notna()].copy()
        df["Ticker"] = df["Ticker"].astype(str).str.strip()
        df = df[~df["Ticker"].isin(["-", "CASH_USD", "USD", "NAN", ""])]
        df["WeightPct"] = pd.to_numeric(df["Weight"], errors="coerce")
        df = df.dropna(subset=["WeightPct"])
        df = df[df["WeightPct"] > 0].sort_values("WeightPct", ascending=False).head(top_n)

        return pd.DataFrame(
            {
                "Index": index_name,
                "Rank": range(1, len(df) + 1),
                "Ticker": df["Ticker"].values,
                "YFTicker": df["Ticker"].map(normalize_yf_ticker).values,
                "Name": df["Name"].astype(str).values,
                "WeightPct": df["WeightPct"].values,
                "WeightDecimal": df["WeightPct"].values / 100.0,
                "Source": f"SSGA:{etf.upper()}",
                "ConstituentsReleaseDate": rel_date,
            }
        )

    def _fetch_ishares_top_holdings(
        self,
        holdings_source: str,
        index_name: str,
        top_n: int,
    ) -> pd.DataFrame:
        url = self.config.holdings_urls.get(holdings_source) or self._require_holdings_url(
            "ishares:iwm"
        )
        resp = self._http_get(url)

        rel_date = (
            self._extract_ishares_release_date(resp.text)
            or dt.date.today().strftime("%Y-%m-%d")
        )
        df = parse_ishares_holdings_csv(resp.text, source_url=url)
        if "Asset Class" in df.columns:
            df = df[df["Asset Class"].astype(str).str.strip() == "Equity"].copy()
        df = df[df["Ticker"].notna()].copy()
        df["Ticker"] = df["Ticker"].astype(str).str.strip()
        df = df[~df["Ticker"].isin(["-", "USD", ""])]
        weight_col = next(
            (c for c in ("Weight (%)", "Market Weight", "Notional Weight") if c in df.columns),
            None,
        )
        if weight_col is None:
            raise ValueError(
                f"Unable to locate weight column in iShares CSV ({url}). Columns: {list(df.columns)}"
            )
        df["WeightPct"] = pd.to_numeric(df[weight_col], errors="coerce")
        df = df.dropna(subset=["WeightPct"])
        df = df[df["WeightPct"] > 0].sort_values("WeightPct", ascending=False).head(top_n)

        source_label = (
            f"iShares:{holdings_source.split(':', 1)[1].upper()}"
            if ":" in holdings_source
            else "iShares"
        )
        return pd.DataFrame(
            {
                "Index": index_name,
                "Rank": range(1, len(df) + 1),
                "Ticker": df["Ticker"].values,
                "YFTicker": df["Ticker"].map(normalize_yf_ticker).values,
                "Name": df["Name"].astype(str).values,
                "WeightPct": df["WeightPct"].values,
                "WeightDecimal": df["WeightPct"].values / 100.0,
                "Source": source_label,
                "ConstituentsReleaseDate": rel_date,
            }
        )

    def _fetch_nasdaq_json_top_holdings(
        self,
        url: str,
        index_name: str,
        top_n: int,
        source_label: str,
        nested_data_key: bool = False,
        filter_preferred: bool = False,
    ) -> pd.DataFrame:
        resp = self._http_get(
            url,
            extra_headers={
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Origin": "https://www.nasdaq.com",
                "Referer": "https://www.nasdaq.com/",
            },
        )
        payload = resp.json()
        data_obj = payload.get("data", {})
        if nested_data_key:
            data_obj = data_obj.get("data", {})
        rows = data_obj.get("rows", [])
        if not rows:
            raise ValueError(f"{source_label} returned no constituent rows.")

        rel_date = dt.date.today().strftime("%Y-%m-%d")
        df = pd.DataFrame(rows)
        name_col = "companyName" if "companyName" in df.columns else "name"
        if filter_preferred and name_col in df.columns:
            df = df[~df[name_col].astype(str).str.contains("Preferred Stock", case=False, na=False)].copy()
        df["MarketCap"] = pd.to_numeric(
            df["marketCap"].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
        df = df.dropna(subset=["symbol", "MarketCap"])
        df = df[df["MarketCap"] > 0].copy()

        total_mcap = df["MarketCap"].sum()
        df["WeightPct"] = df["MarketCap"] / total_mcap * 100.0
        df["Ticker"] = df["symbol"].astype(str).str.strip()
        df = df.sort_values("WeightPct", ascending=False).head(top_n)

        return pd.DataFrame(
            {
                "Index": index_name,
                "Rank": range(1, len(df) + 1),
                "Ticker": df["Ticker"].values,
                "YFTicker": df["Ticker"].map(normalize_yf_ticker).values,
                "Name": df[name_col].astype(str).values,
                "WeightPct": df["WeightPct"].values,
                "WeightDecimal": df["WeightPct"].values / 100.0,
                "Source": source_label,
                "ConstituentsReleaseDate": rel_date,
            }
        )

    def fetch_index_top_constituents(
        self,
        index_specs: Sequence[IndexSpec],
        top_n: int = 30,
        save_raw: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch top-N holdings and index weights for every configured index.

        Saves versioned per-index snapshots under inputs/data/holdings_<INDEX>_<YYYYMMDD>.csv
        when components change; leaves existing snapshot untouched when components match.
        """
        frames: List[pd.DataFrame] = []
        today_str = dt.date.today().strftime("%Y-%m-%d")
        for spec in index_specs:
            src = spec.holdings_source.lower()
            latest_path, latest_rel_date = self._find_latest_holdings_snapshot(spec.name)
            try:
                if src.startswith("ssga:"):
                    etf = src.split(":", 1)[1]
                    df = self._fetch_ssga_top_holdings(etf, spec.name, top_n)
                elif src.startswith("ishares:"):
                    df = self._fetch_ishares_top_holdings(src, spec.name, top_n)
                elif src == "nasdaq_api":
                    df = self._fetch_nasdaq_json_top_holdings(
                        url=self._require_holdings_url("nasdaq_api"),
                        index_name=spec.name,
                        top_n=top_n,
                        source_label="NasdaqAPI:NASDAQ",
                        nested_data_key=False,
                        filter_preferred=True,
                    )
                elif src == "nasdaq100_api":
                    df = self._fetch_nasdaq_json_top_holdings(
                        url=self._require_holdings_url("nasdaq100_api"),
                        index_name=spec.name,
                        top_n=top_n,
                        source_label="NasdaqAPI:NDX100",
                        nested_data_key=True,
                        filter_preferred=False,
                    )
                else:
                    raise ValueError(f"Unsupported holdings_source: {spec.holdings_source}")

                if df is not None and not df.empty:
                    df = df.copy()
                    if "ConstituentsReleaseDate" not in df.columns or df["ConstituentsReleaseDate"].isna().all():
                        df["ConstituentsReleaseDate"] = today_str
                    rel_date = str(df["ConstituentsReleaseDate"].iloc[0] or today_str)
                    if save_raw:
                        existing_df = (
                            pd.read_csv(latest_path)
                            if latest_path is not None and latest_path.is_file()
                            else None
                        )
                        if existing_df is not None and self.constituents_equal(existing_df, df):
                            kept_rel = (
                                str(existing_df["ConstituentsReleaseDate"].iloc[0])
                                if "ConstituentsReleaseDate" in existing_df.columns
                                and existing_df["ConstituentsReleaseDate"].notna().any()
                                else (latest_rel_date or rel_date)
                            )
                            df["ConstituentsReleaseDate"] = kept_rel
                        else:
                            raw_path = self._holdings_path(spec.name, release_date=rel_date)
                            raw_path.parent.mkdir(parents=True, exist_ok=True)
                            df.to_csv(raw_path, index=False)
                frames.append(df)
            except Exception:
                if save_raw and latest_path is not None and latest_path.is_file():
                    fallback_df = pd.read_csv(latest_path)
                    if "ConstituentsReleaseDate" not in fallback_df.columns:
                        fallback_df["ConstituentsReleaseDate"] = latest_rel_date or today_str
                    frames.append(fallback_df)
                else:
                    raise

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def merge_constituent_tickers(constituents_df: pd.DataFrame) -> List[str]:
        """Merge and deduplicate Yahoo Finance tickers across all index top-N lists."""
        return sorted(constituents_df["YFTicker"].dropna().unique().tolist())

    def _parse_rule_6c11_bytes(self, content: bytes, source_url: str) -> pd.Series:
        """
        Parse daily (or snapshot) shares-outstanding history from SSGA navhist XLSX,
        ProShares historical_nav CSV, iShares latest-holdings CSV, or generic Rule 6c-11 CSV.
        """
        low_src = source_url.lower()

        # 1. SSGA navhist-*.xlsx or generic Excel workbook
        if low_src.endswith((".xlsx", ".xls")):
            raw_xl = pd.read_excel(io.BytesIO(content), header=None)
            header_idx = None
            for r in range(len(raw_xl)):
                row_vals = [str(v).strip().lower() for v in raw_xl.iloc[r].tolist()]
                if any(v in {"date", "as_of_date", "as of date"} for v in row_vals) and any(
                    "share" in v for v in row_vals
                ):
                    header_idx = r
                    break
            if header_idx is None:
                return pd.Series(dtype="float64")
            cols = [str(v).strip() for v in raw_xl.iloc[header_idx].tolist()]
            df = raw_xl.iloc[header_idx + 1 :].copy()
            df.columns = cols
        else:
            text = content.decode("utf-8", errors="ignore").lstrip("\ufeff")
            # 2. Check for iShares snapshot metadata preamble ('Fund Holdings as of' + 'Shares Outstanding')
            as_of_match = re.search(
                r'Fund Holdings as of,\s*"?([^"\r\n]+)"?', text, flags=re.IGNORECASE
            )
            shares_match = re.search(
                r'Shares Outstanding,\s*"?([0-9,.\s]+)"?', text, flags=re.IGNORECASE
            )
            if as_of_match and shares_match:
                dt_val = pd.to_datetime(as_of_match.group(1).strip(), errors="coerce")
                sh_val = self._clean_num(shares_match.group(1))
                if pd.notna(dt_val) and pd.notna(sh_val):
                    return pd.Series(
                        [sh_val],
                        index=pd.DatetimeIndex([pd.Timestamp(dt_val).tz_localize(None).normalize()], name="date"),
                        dtype="float64",
                    )
            df = pd.read_csv(io.StringIO(text))

        if df is None or df.empty:
            return pd.Series(dtype="float64")

        cols_low = {str(c).lower().strip(): c for c in df.columns}
        d_col = cols_low.get("date") or cols_low.get("as_of_date") or cols_low.get("as of date")
        s_col = (
            cols_low.get("shares_outstanding")
            or cols_low.get("shares outstanding")
            or cols_low.get("shares outstanding (000)")
            or cols_low.get("shares")
        )
        if not d_col or not s_col:
            return pd.Series(dtype="float64")

        scale = 1000.0 if "(000)" in str(s_col).lower() else 1.0
        dt_series = pd.to_datetime(df[d_col], errors="coerce").dt.tz_localize(None).dt.normalize()
        sh_series = df[s_col].map(self._clean_num) * scale
        out = pd.Series(sh_series.values, index=dt_series, dtype="float64")
        out = out[out.index.notna()].dropna()
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out.index.name = "date"
        return out

    def fetch_rule_6c11_shares(
        self,
        rule_6c11_overrides: Optional[Dict[str, str]] = None,
        target_tickers: Optional[Iterable[str]] = None,
        etf_modes: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch Rule 6c-11 ETF shares outstanding across product URLs / local CSVs and
        save/update flat per-ticker CSVs under inputs/data/rule_6c11_<TICKER>.csv.
        """
        merged_sources: Dict[str, str] = {
            str(k).strip().upper(): str(v).strip()
            for k, v in self.config.rule_6c11_sources.items()
            if str(k).strip() and str(v).strip()
        }
        if rule_6c11_overrides:
            for k, v in rule_6c11_overrides.items():
                if str(k).strip() and v is not None and str(v).strip():
                    merged_sources[str(k).strip().upper()] = str(v).strip()

        if not merged_sources:
            return pd.DataFrame()

        allowed: Optional[set[str]] = None
        if target_tickers is not None:
            allowed = {str(t).strip().upper() for t in target_tickers if str(t).strip()}

        modes = {str(k).upper(): str(v) for k, v in (etf_modes or {}).items()}
        series_map: Dict[str, pd.Series] = {}

        for ticker, src in merged_sources.items():
            if allowed is not None and ticker not in allowed:
                continue

            raw_path = self._rule_6c11_path(ticker)
            existing_s = pd.Series(dtype="float64")
            if raw_path.is_file():
                try:
                    ex_df = pd.read_csv(raw_path, index_col="date", parse_dates=True)
                    if "shares_outstanding" in ex_df.columns:
                        existing_s = pd.to_numeric(ex_df["shares_outstanding"], errors="coerce").dropna()
                        existing_s.index = pd.to_datetime(existing_s.index).tz_localize(None).normalize()
                except Exception:
                    existing_s = pd.Series(dtype="float64")

            fetched_s = pd.Series(dtype="float64")
            try:
                if src.startswith(("http://", "https://")):
                    resp = self._http_get(src)
                    fetched_s = self._parse_rule_6c11_bytes(resp.content, src)
                else:
                    p = Path(src)
                    if p.exists():
                        fetched_s = self._parse_rule_6c11_bytes(p.read_bytes(), str(p))
            except Exception as exc:
                print(f"[WARN] Rule 6c-11 fetch skipped for {ticker} ({src}): {exc}")

            if not existing_s.empty and not fetched_s.empty:
                combined_s = pd.concat([existing_s, fetched_s], axis=0)
                combined_s = combined_s[~combined_s.index.duplicated(keep="last")].sort_index()
            elif not fetched_s.empty:
                combined_s = fetched_s
            else:
                combined_s = existing_s

            if combined_s.empty:
                continue

            existed = raw_path.is_file()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            out_df = pd.DataFrame(
                {
                    "shares_outstanding": combined_s,
                    "creation_redemption_mode": modes.get(ticker, "non_cash"),
                },
                index=combined_s.index,
            )
            out_df.index.name = "date"
            out_df.to_csv(raw_path, index_label="date")
            action_lbl = "Updated" if existed else "Created"
            if not fetched_s.empty:
                print(f"[INFO] {action_lbl} Rule 6c-11 CSV: {raw_path} ({len(out_df)} dates)")
            series_map[ticker] = combined_s

        if not series_map:
            return pd.DataFrame()
        return pd.DataFrame(series_map).sort_index()
