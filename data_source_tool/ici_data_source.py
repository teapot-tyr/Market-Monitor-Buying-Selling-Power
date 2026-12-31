from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None

try:
    import xlrd
except ImportError:
    xlrd = None


DEFAULT_ICI_SOURCE_CONFIG_PATH = "data_source_tool/ici_source_config.json"


@dataclass
class ICISourceConfig:
    """Static transport, dataset URL, fallback, and raw-persistence config for ICI pulls."""

    ici_datasets: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    ici_default_min_valid_year: int = 1990
    consecutive_misses_limit: int = 2
    ici_use_local_fallback: bool = True
    ici_archive_dir: str = str(Path("inputs") / "data")
    ici_archive_years: List[int] = field(default_factory=lambda: list(range(2015, 2025)))
    ici_weekly_fallback_filename: str = "weekly.csv"
    ici_weekly_gap_threshold_days: int = 20
    ici_raw_output_dir: str = str(Path("inputs") / "data")
    ici_raw_filename_template: str = "{dataset}_raw.csv"
    http_timeout: int = 20
    http_retries: int = 2
    http_backoff_sec: float = 0.8
    user_agent: str = "Mozilla/5.0 (compatible; RetailFlowMonitor/1.0)"
    config_path: Optional[str] = field(default=None, repr=False)


def load_ici_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ICISourceConfig:
    """Load ICI source configuration from JSON and apply optional overrides."""
    defaults = ICISourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"ICI source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_ICI_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "ici_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"ICI config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    if "ici_datasets" in data and isinstance(data["ici_datasets"], dict):
        data["ici_datasets"] = {
            str(k): (str(v[0]), str(v[1])) for k, v in data["ici_datasets"].items()
        }

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = ICISourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class ICIDataSource:
    """Standalone ICI Mutual Fund, ETF, and Money Market dataset puller & raw CSV manager."""

    def __init__(self, config: Optional[ICISourceConfig] = None):
        self.config = config or load_ici_source_config()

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

    def _http_get(self, url: str, quiet_404: bool = False) -> Optional[bytes]:
        if requests is None:
            return None
        eff_timeout = self.config.http_timeout
        eff_retries = self.config.http_retries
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
            print(f"[WARN] ICI GET failed for {url}: {last_exc}")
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

    def resolve_ici_years(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[int]:
        """Convert start_date and end_date uniformly into inclusive workbook years."""
        if start_date:
            parsed_start = pd.to_datetime(start_date, errors="coerce")
            min_yr = int(parsed_start.year) if pd.notna(parsed_start) else self.config.ici_default_min_valid_year
        else:
            min_yr = self.config.ici_default_min_valid_year

        if end_date:
            parsed_end = pd.to_datetime(end_date, errors="coerce")
            max_yr = int(parsed_end.year) if pd.notna(parsed_end) else dt.date.today().year
        else:
            max_yr = dt.date.today().year

        if min_yr > max_yr:
            min_yr = max_yr
        return list(range(min_yr, max_yr + 1))

    @staticmethod
    def _filter_date_range(
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        out = df
        if start_date:
            start_ts = pd.to_datetime(start_date, errors="coerce")
            if pd.notna(start_ts):
                out = out[out.index >= pd.Timestamp(start_ts).tz_localize(None).normalize()]
        if end_date:
            end_ts = pd.to_datetime(end_date, errors="coerce")
            if pd.notna(end_ts):
                out = out[out.index <= pd.Timestamp(end_ts).tz_localize(None).normalize()]
        return out

    @staticmethod
    def _merge_prefer_more_complete(
        frames: List[pd.DataFrame],
        control_suffixes: Tuple[str, ...] = ("_is_weekly", "_freq_weeks"),
    ) -> pd.DataFrame:
        """
        Concatenate DataFrames chronologically, resolving overlapping dates by keeping
        the row version with more available (finite, non-null) data field values.
        Later frames win ties so newer revisions replace equally complete rows.
        """
        non_empty = [f for f in frames if f is not None and not f.empty]
        if not non_empty:
            return pd.DataFrame()

        combined = pd.concat(non_empty, axis=0, sort=False).sort_index(kind="mergesort")
        combined.index = pd.to_datetime(combined.index, errors="coerce").tz_localize(None).normalize()
        combined = combined[combined.index.notna()]
        if combined.empty or not combined.index.duplicated().any():
            return combined

        data_cols = [c for c in combined.columns if not str(c).endswith(control_suffixes)]
        if not data_cols:
            data_cols = list(combined.columns)
        numeric_data = (
            combined[data_cols]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        completeness = numeric_data.notna().sum(axis=1)

        order = pd.DataFrame(
            {
                "_date": combined.index,
                "_count": completeness.to_numpy(),
                "_pos": np.arange(len(combined)),
            }
        )
        winners = (
            order.sort_values(["_date", "_count", "_pos"], kind="mergesort")
            .drop_duplicates(subset=["_date"], keep="last")["_pos"]
            .to_numpy()
        )
        return combined.iloc[winners].sort_index(kind="mergesort")

    @staticmethod
    def truncate_to_earliest_valid_record(
        df: pd.DataFrame,
        control_suffixes: Tuple[str, ...] = ("_is_weekly", "_freq_weeks"),
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        clean = df.copy()
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean[clean.index.notna()].sort_index()
        if clean.empty:
            return clean

        clean = clean.replace([np.inf, -np.inf], np.nan)
        data_cols = [c for c in clean.columns if not str(c).endswith(control_suffixes)]
        if not data_cols:
            data_cols = list(clean.columns)
        for col in data_cols:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

        valid_mask = clean[data_cols].notna().any(axis=1)
        if not valid_mask.any():
            return pd.DataFrame(columns=clean.columns)
        earliest_valid = clean.index[valid_mask].min()
        return clean.loc[earliest_valid:]

    @staticmethod
    def _parse_sheet_date_unbounded(
        val: object,
        datemode: Optional[int] = None,
        cell_type: Optional[int] = None,
    ) -> pd.Timestamp:
        """Parse a cell as a calendar date purely from cell content (no pull-window filter)."""
        if xlrd is not None and cell_type == xlrd.XL_CELL_DATE and datemode is not None:
            try:
                return pd.Timestamp(xlrd.xldate_as_datetime(float(val), datemode)).normalize()
            except Exception:
                return pd.NaT
        s = str(val).strip()
        if not s or re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            return pd.NaT
        parsed = pd.to_datetime(s, errors="coerce")
        if pd.isna(parsed):
            return pd.NaT
        return pd.Timestamp(parsed).tz_localize(None).normalize()

    @classmethod
    def _detect_ici_header_and_data_start(
        cls,
        sh: "xlrd.sheet.Sheet",
        datemode: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[int], List[int]]:
        """
        Detect (header_start, first_data, header_rows) purely from sheet structure.

        Header detection is standalone and never depends on start_date, end_date,
        or any data-pull settings.
        """
        if sh.nrows < 3 or sh.ncols < 2:
            return None, None, []

        header_start = None
        for r in range(min(30, sh.nrows)):
            if str(sh.cell_value(r, 0)).strip().lower() == "date":
                header_start = r
                break
        if header_start is None:
            return None, None, []

        first_data = None
        for r in range(header_start + 1, sh.nrows):
            if pd.isna(
                cls._parse_sheet_date_unbounded(
                    sh.cell_value(r, 0), datemode=datemode, cell_type=sh.cell_type(r, 0)
                )
            ):
                continue
            if any(pd.notna(cls._clean_num(sh.cell_value(r, c))) for c in range(1, sh.ncols)):
                first_data = r
                break
        if first_data is None:
            return header_start, None, []

        header_end = first_data - 1
        while header_end > header_start and all(
            str(sh.cell_value(header_end, c)).strip() == "" for c in range(1, sh.ncols)
        ):
            header_end -= 1

        return header_start, first_data, list(range(header_start, header_end + 1))

    @staticmethod
    def _format_ici_col_name(dataset_key: str, raw_tokens: List[str]) -> Optional[str]:
        tokens = [t.strip() for t in raw_tokens if str(t).strip()]
        if not tokens:
            return None

        if dataset_key == "ici_mm_summary":
            low_tokens = [t.lower() for t in tokens]
            if any("class" in lt for lt in low_tokens):
                return None

        block_aliases = {
            "total - all money market funds": "all",
            "institutional money market funds": "inst",
            "retail money market funds": "retail",
        }
        slugs: List[str] = []
        for tok in tokens:
            mapped = block_aliases.get(tok.lower(), tok)
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", mapped.lower()).strip("_")
            if slug and (not slugs or slug != slugs[-1]):
                slugs.append(slug)

        if not slugs:
            return None
        return f"{dataset_key}_{'_'.join(slugs)}"

    def _parse_ici_xls_sheet(
        self,
        wb: "xlrd.Book",
        sh: "xlrd.sheet.Sheet",
        dataset_key: str,
    ) -> Optional[pd.DataFrame]:
        header_start, first_data, header_rows = self._detect_ici_header_and_data_start(
            sh, datemode=wb.datemode
        )
        if header_start is None or first_data is None or not header_rows:
            return None

        grid: Dict[Tuple[int, int], str] = {}
        for r in header_rows:
            for c in range(sh.ncols):
                grid[(r, c)] = str(sh.cell_value(r, c)).strip()
        for rlo, rhi, clo, chi in getattr(sh, "merged_cells", []):
            top_val = str(sh.cell_value(rlo, clo)).strip()
            if not top_val:
                continue
            for r in range(rlo, rhi):
                if r in header_rows:
                    for c in range(clo, chi):
                        grid[(r, c)] = top_val

        dates: List[pd.Timestamp] = []
        row_indices: List[int] = []
        row_freqs: List[str] = []
        current_freq = "weekly" if dataset_key == "ici_mm_summary" else "monthly"

        for r in range(header_start + 1, sh.nrows):
            raw_c0 = sh.cell_value(r, 0)
            dt_val = self._parse_sheet_date_unbounded(
                raw_c0, datemode=wb.datemode, cell_type=sh.cell_type(r, 0)
            )
            if pd.isna(dt_val):
                label = str(raw_c0).strip().lower()
                if "weekly" in label:
                    current_freq = "weekly"
                elif "monthly" in label:
                    current_freq = "monthly"
                continue
            if r >= first_data:
                dates.append(dt_val)
                row_indices.append(r)
                row_freqs.append(current_freq)

        if not dates:
            return None

        numeric_cols: Dict[str, List[float]] = {}
        for c in range(1, sh.ncols):
            vals = [self._clean_num(sh.cell_value(r, c)) for r in row_indices]
            if not any(pd.notna(v) for v in vals):
                continue
            raw_tokens = [grid.get((r, c), "") for r in header_rows]
            col_name = self._format_ici_col_name(dataset_key, raw_tokens)
            if col_name is None:
                continue
            if col_name in numeric_cols:
                suffix = 2
                while f"{col_name}_{suffix}" in numeric_cols:
                    suffix += 1
                col_name = f"{col_name}_{suffix}"
            numeric_cols[col_name] = vals

        if not numeric_cols:
            return None

        out = pd.DataFrame(numeric_cols, index=pd.DatetimeIndex(dates, name="date"))
        if dataset_key in ("ici_mf_flows", "ici_etf_flows"):
            out[f"{dataset_key}_is_weekly"] = pd.Series(
                [1.0 if f == "weekly" else 0.0 for f in row_freqs], index=out.index
            )
            out[f"{dataset_key}_freq_weeks"] = pd.Series(
                [1.0 if f == "weekly" else dt_v.days_in_month / 7.0 for f, dt_v in zip(row_freqs, out.index)],
                index=out.index,
            )
        return out.sort_index()

    def parse_ici_blob(
        self,
        blob: bytes,
        dataset_key: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        if xlrd is not None:
            try:
                wb = xlrd.open_workbook(file_contents=blob, formatting_info=True)
                sheet_frames: List[pd.DataFrame] = []
                for sh in wb.sheets():
                    parsed = self._parse_ici_xls_sheet(wb, sh, dataset_key)
                    if parsed is not None and not parsed.empty:
                        sheet_frames.append(parsed)
                if sheet_frames:
                    merged = self._merge_prefer_more_complete(sheet_frames)
                    return self._filter_date_range(merged, start_date=start_date, end_date=end_date)
            except Exception:
                pass

        raw_frames: List[pd.DataFrame] = []
        try:
            xl = pd.ExcelFile(io.BytesIO(blob))
            for sh_name in xl.sheet_names:
                df_sh = xl.parse(sh_name)
                if df_sh is not None and not df_sh.empty:
                    raw_frames.append(df_sh)
        except Exception:
            df_flat = self._read_table_bytes(blob)
            if df_flat is not None and not df_flat.empty:
                raw_frames.append(df_flat)

        parsed_frames: List[pd.DataFrame] = []
        for raw_df in raw_frames:
            date_col = raw_df.columns[0]
            df = raw_df.copy()
            df["date"] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.dropna(subset=["date"])
            df = df.set_index("date").sort_index()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            numeric_cols: Dict[str, pd.Series] = {}
            for col in df.columns:
                if col == date_col:
                    continue
                cleaned = df[col].map(self._clean_num)
                if cleaned.notna().any():
                    col_name = self._format_ici_col_name(dataset_key, [str(col)])
                    if col_name:
                        numeric_cols[col_name] = cleaned
            if numeric_cols:
                parsed_frames.append(pd.DataFrame(numeric_cols, index=df.index))

        if not parsed_frames:
            return None
        merged = self._merge_prefer_more_complete(parsed_frames)
        return self._filter_date_range(merged, start_date=start_date, end_date=end_date)

    def _find_local_fallbacks(self, dataset_key: str, years: List[int]) -> List[Path]:
        archive_dir = Path(self.config.ici_archive_dir)
        if not archive_dir.exists():
            return []

        _, local_tmpl = self.config.ici_datasets[dataset_key]
        stem_pattern = Path(local_tmpl.format(archive_dir=archive_dir, year="{year}")).stem
        prefix = stem_pattern.replace("_{year}", "")

        paths: List[Path] = []
        for yr in sorted(set(years + list(self.config.ici_archive_years))):
            for ext in (".xls", ".xlsx", ".csv"):
                p = archive_dir / f"{prefix}_{yr}{ext}"
                if p.exists() and p not in paths:
                    paths.append(p)
        weekly_name = self.config.ici_weekly_fallback_filename
        if dataset_key == "ici_etf_flows" and weekly_name and (archive_dir / weekly_name).exists():
            paths.append(archive_dir / weekly_name)
        return paths

    def _raw_csv_path(self, dataset_key: str) -> Path:
        return Path(self.config.ici_raw_output_dir) / self.config.ici_raw_filename_template.format(
            dataset=dataset_key
        )

    def fetch_datasets_raw(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch raw ICI datasets and update/create per-dataset raw CSV files under inputs/data/.

        Returns a dict mapping dataset_key -> native-frequency raw DataFrame.
        """
        years = self.resolve_ici_years(
            start_date=start_date,
            end_date=end_date,
        )
        auto_discover_earliest = not bool(start_date)
        miss_limit = max(1, int(self.config.consecutive_misses_limit))

        results: Dict[str, pd.DataFrame] = {}
        for dataset_key, (remote_tmpl, _) in self.config.ici_datasets.items():
            raw_path = self._raw_csv_path(dataset_key)
            existing_df = pd.DataFrame()
            if raw_path.is_file():
                try:
                    existing_df = pd.read_csv(raw_path, index_col="date", parse_dates=True)
                    existing_df.index = pd.to_datetime(existing_df.index).tz_localize(None)
                except Exception:
                    existing_df = pd.DataFrame()

            ds_years = list(years)
            parse_start = start_date
            if not existing_df.empty:
                ex_max = pd.to_datetime(existing_df.index).max()
                filtered_years = [yr for yr in ds_years if yr >= int(ex_max.year)]
                if filtered_years:
                    ds_years = filtered_years
                # During updates, keep overlapping workbook rows so completeness checks
                # can pick the version with more available field values.
                parse_start = None

            probe_years = list(reversed(ds_years)) if auto_discover_earliest else ds_years
            collected: List[Tuple[int, pd.DataFrame]] = []
            seen_hashes = set()
            consecutive_misses = 0

            for yr in probe_years:
                remote_url = remote_tmpl.format(year=yr)
                blob = self._http_get(remote_url, quiet_404=True)
                if not blob:
                    if auto_discover_earliest and (collected or seen_hashes):
                        consecutive_misses += 1
                        if consecutive_misses >= miss_limit:
                            break
                    continue

                consecutive_misses = 0
                digest = hashlib.sha256(blob).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

                parsed = self.parse_ici_blob(
                    blob, dataset_key, start_date=parse_start, end_date=end_date
                )
                if parsed is not None and not parsed.empty:
                    print(
                        f"[INFO] Loaded {dataset_key} ({yr}) from {remote_url}: "
                        f"{parsed.shape[0]} rows ({parsed.index.min().date()} to {parsed.index.max().date()})"
                    )
                    collected.append((yr, parsed))

            collected.sort(key=lambda item: item[0])
            parts = [df for _, df in collected]

            if not parts and self.config.ici_use_local_fallback:
                for p in self._find_local_fallbacks(dataset_key, years):
                    parsed = self.parse_ici_blob(
                        p.read_bytes(), dataset_key, start_date=start_date, end_date=end_date
                    )
                    if parsed is not None and not parsed.empty:
                        print(f"[INFO] Loaded {dataset_key} fallback from {p}")
                        parts.append(parsed)

            if parts:
                fetched_df = self._merge_prefer_more_complete(parts)
                fetched_df = self.truncate_to_earliest_valid_record(fetched_df)
            else:
                fetched_df = pd.DataFrame()

            if not existing_df.empty and not fetched_df.empty:
                merged = self._merge_prefer_more_complete([existing_df, fetched_df])
                merged = self.truncate_to_earliest_valid_record(merged)
            elif not fetched_df.empty:
                merged = fetched_df
            else:
                merged = existing_df

            if merged.empty:
                continue

            if dataset_key in ("ici_mf_flows", "ici_etf_flows"):
                freq_col = f"{dataset_key}_freq_weeks"
                if freq_col not in merged.columns:
                    gaps = merged.index.to_series().diff().dt.days
                    is_wk = (gaps < self.config.ici_weekly_gap_threshold_days).fillna(False)
                    merged[f"{dataset_key}_is_weekly"] = is_wk.astype(float)
                    merged[freq_col] = np.where(is_wk, 1.0, merged.index.days_in_month / 7.0)

            existed = raw_path.is_file()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(raw_path, index_label="date")
            action_lbl = "Updated" if existed else "Created"
            print(f"[INFO] {action_lbl} ICI raw CSV: {raw_path} ({len(merged)} rows)")
            results[dataset_key] = merged

        return results
