from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

try:
    from fredapi import Fred
except ImportError:
    Fred = None


DEFAULT_FED_SOURCE_CONFIG_PATH = "data_source_tool/fed_source_config.json"


@dataclass
class FedSourceConfig:
    """Static API credentials, series catalog, retry, and raw-persistence config for FRED pulls."""

    fred_api_key: Optional[str] = None
    fred_api_key_env: str = "FRED_API_KEY"
    fred_series: Dict[str, str] = field(default_factory=dict)
    raw_output_dir: str = str(Path("inputs") / "data")
    raw_series_filename_template: str = "fred_{alias}.csv"
    raw_combined_filename: str = "fred_raw_series.csv"
    default_observation_start: str = "2000-01-01"
    overlap_refresh_days: int = 7
    max_retries: int = 3
    retry_backoff_sec: float = 0.8
    config_path: Optional[str] = field(default=None, repr=False)


def _safe_series_token(alias: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(alias).strip().lower()).strip("_")
    return cleaned or "series"


def load_fed_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> FedSourceConfig:
    """Load Fed/FRED source configuration from JSON and apply optional overrides."""
    defaults = FedSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"Fed source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_FED_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "fed_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"Fed config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    raw_series = data.get("fred_series")
    if raw_series is not None:
        if not isinstance(raw_series, dict):
            raise ValueError("'fred_series' in fed source config must be a JSON object.")
        data["fred_series"] = {
            str(k).strip(): str(v).strip()
            for k, v in raw_series.items()
            if str(k).strip() and v is not None and str(v).strip()
        }

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = FedSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class FedDataSource:
    """Standalone Federal Reserve / FRED data puller with incremental raw CSV persistence."""

    def __init__(self, config: Optional[FedSourceConfig] = None):
        self.config = config or load_fed_source_config()
        self.fred = self._build_fred_client()

    def _resolved_api_key(self) -> Optional[str]:
        if self.config.fred_api_key and str(self.config.fred_api_key).strip():
            return str(self.config.fred_api_key).strip()
        env_name = str(self.config.fred_api_key_env or "").strip()
        if env_name:
            env_val = os.getenv(env_name)
            if env_val and str(env_val).strip():
                return str(env_val).strip()
        return None

    def _build_fred_client(self) -> Any:
        key = self._resolved_api_key()
        if Fred is not None and key:
            return Fred(api_key=key)
        return None

    def _raw_series_path(self, alias: str) -> Optional[Path]:
        if not self.config.raw_output_dir or not self.config.raw_series_filename_template:
            return None
        token = _safe_series_token(alias)
        return Path(self.config.raw_output_dir) / self.config.raw_series_filename_template.format(
            alias=token
        )

    def _raw_combined_path(self) -> Optional[Path]:
        if not self.config.raw_output_dir or not self.config.raw_combined_filename:
            return None
        return Path(self.config.raw_output_dir) / self.config.raw_combined_filename

    @staticmethod
    def _read_cached_series(path: Path, alias: str) -> pd.Series:
        if not path.is_file():
            return pd.Series(dtype="float64", name=alias)
        try:
            df = pd.read_csv(path, index_col="date", parse_dates=True)
        except Exception:
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
            except Exception:
                return pd.Series(dtype="float64", name=alias)
        if df.empty:
            return pd.Series(dtype="float64", name=alias)
        col = alias if alias in df.columns else df.columns[0]
        idx = pd.to_datetime(df.index, errors="coerce")
        valid = idx.notna()
        s = pd.to_numeric(df.loc[valid, col], errors="coerce")
        s.index = idx[valid].tz_localize(None)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s.name = alias
        return s

    @staticmethod
    def _write_cached_series(path: Path, alias: str, series: pd.Series) -> bool:
        existed = path.is_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = series.copy()
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean[clean.index.notna()]
        clean.index = clean.index.tz_localize(None)
        clean = clean[~clean.index.duplicated(keep="last")].sort_index()
        clean.name = alias
        out_df = clean.to_frame(name=alias)
        out_df.index.name = "date"
        out_df.to_csv(path, date_format="%Y-%m-%d")
        return existed

    def _compute_missing_windows(
        self,
        cached: pd.Series,
        eff_start: str,
        eff_end: str,
    ) -> List[Tuple[str, str]]:
        if cached.empty:
            return [(eff_start, eff_end)]
        min_dt = pd.Timestamp(cached.index.min()).strftime("%Y-%m-%d")
        max_dt = pd.Timestamp(cached.index.max()).strftime("%Y-%m-%d")
        windows: List[Tuple[str, str]] = []
        if eff_start < min_dt:
            backfill_end = (pd.Timestamp(min_dt) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if eff_start <= backfill_end:
                windows.append((eff_start, backfill_end))
        if eff_end > max_dt:
            overlap = max(0, int(self.config.overlap_refresh_days))
            overlap_start = (pd.Timestamp(max_dt) - pd.Timedelta(days=overlap)).strftime("%Y-%m-%d")
            tail_start = max(eff_start, overlap_start)
            if tail_start <= eff_end:
                windows.append((tail_start, eff_end))
        return windows

    def _fetch_remote_series(
        self,
        code: str,
        alias: str,
        obs_start: str,
        obs_end: str,
    ) -> pd.Series:
        if self.fred is None:
            return pd.Series(dtype="float64", name=alias)
        retries = max(1, int(self.config.max_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                raw = self.fred.get_series(
                    code,
                    observation_start=obs_start,
                    observation_end=obs_end,
                )
                if raw is None or len(raw) == 0:
                    return pd.Series(dtype="float64", name=alias)
                idx = pd.to_datetime(raw.index, errors="coerce")
                valid = idx.notna()
                s = pd.to_numeric(raw.loc[valid], errors="coerce")
                s.index = idx[valid].tz_localize(None)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                s.name = alias
                return s
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(float(self.config.retry_backoff_sec) * (2**attempt))
        if last_exc is not None:
            print(f"[WARN] FRED {code} ({alias}) skipped: {last_exc}")
        return pd.Series(dtype="float64", name=alias)

    @staticmethod
    def _merge_series(cached: pd.Series, fetched_parts: List[pd.Series], alias: str) -> pd.Series:
        parts = ([cached] if not cached.empty else []) + [p for p in fetched_parts if not p.empty]
        if not parts:
            return pd.Series(dtype="float64", name=alias)
        merged = pd.concat(parts)
        merged.index = pd.to_datetime(merged.index, errors="coerce").tz_localize(None)
        merged = merged[merged.index.notna()]
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.name = alias
        return merged

    def _merge_and_write_combined_csv(self, df: pd.DataFrame) -> None:
        combined_path = self._raw_combined_path()
        if combined_path is None or df.empty:
            return
        existed = combined_path.is_file()
        existing = pd.DataFrame()
        if existed:
            try:
                existing = pd.read_csv(combined_path, index_col="date", parse_dates=True)
                existing.index = pd.to_datetime(existing.index, errors="coerce").tz_localize(None)
                existing = existing[existing.index.notna()]
            except Exception:
                existing = pd.DataFrame()
        if not existing.empty:
            all_idx = existing.index.union(df.index)
            all_cols = list(dict.fromkeys([*existing.columns, *df.columns]))
            merged = existing.reindex(index=all_idx, columns=all_cols)
            for col in df.columns:
                non_null = df[col].dropna()
                if not non_null.empty:
                    merged.loc[non_null.index, col] = non_null
            merged = merged.sort_index()
        else:
            merged = df.sort_index()
        merged.index.name = "date"
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(combined_path, date_format="%Y-%m-%d")
        action = "Updated" if existed else "Created"
        print(f"[INFO] {action} FRED combined raw CSV: {combined_path} ({len(merged)} rows x {merged.shape[1]} series)")

    def fetch_fred_series_raw(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        series_map: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Pull configured FRED series incrementally and persist/update raw CSVs under inputs/data/.

        When per-series raw files exist, existing history is preserved and only missing prefix
        or tail windows (including overlap refresh) are fetched.
        """
        target_series = dict(series_map) if series_map is not None else dict(self.config.fred_series)
        if not target_series:
            return pd.DataFrame()

        eff_start = (
            start_date.strip()
            if (start_date and str(start_date).strip())
            else self.config.default_observation_start
        )
        eff_end = (
            end_date.strip()
            if (end_date and str(end_date).strip())
            else dt.date.today().strftime("%Y-%m-%d")
        )

        series_out: Dict[str, pd.Series] = {}
        created_count = 0
        updated_count = 0
        reused_count = 0

        for alias, code in target_series.items():
            series_path = self._raw_series_path(alias)
            cached = (
                self._read_cached_series(series_path, alias)
                if series_path is not None
                else pd.Series(dtype="float64", name=alias)
            )
            windows = self._compute_missing_windows(cached, eff_start, eff_end)
            fetched_parts: List[pd.Series] = []
            if windows and self.fred is not None:
                for w_start, w_end in windows:
                    part = self._fetch_remote_series(code, alias, w_start, w_end)
                    if not part.empty:
                        fetched_parts.append(part)

            merged = self._merge_series(cached, fetched_parts, alias)
            if not merged.empty and series_path is not None and (fetched_parts or not series_path.is_file()):
                existed = self._write_cached_series(series_path, alias, merged)
                if existed:
                    updated_count += 1
                else:
                    created_count += 1
            elif not merged.empty:
                reused_count += 1

            if not merged.empty:
                sliced = merged.loc[
                    (merged.index >= pd.Timestamp(eff_start))
                    & (merged.index <= pd.Timestamp(eff_end))
                ]
                series_out[alias] = sliced if not sliced.empty else merged.loc[merged.index <= pd.Timestamp(eff_end)]

        if created_count or updated_count:
            print(
                f"[INFO] FRED per-series raw CSVs: {created_count} created, {updated_count} updated, "
                f"{reused_count} cached in {self.config.raw_output_dir}"
            )

        non_empty = {k: v for k, v in series_out.items() if not v.empty}
        if not non_empty:
            return pd.DataFrame()

        raw_df = pd.DataFrame(non_empty).sort_index()
        raw_df.index.name = "date"
        self._merge_and_write_combined_csv(raw_df)
        return raw_df


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pull raw Federal Reserve / FRED series incrementally.")
    parser.add_argument("--config", default=DEFAULT_FED_SOURCE_CONFIG_PATH, help="Path to fed_source_config.json")
    parser.add_argument("--start-date", default=None, help="Observation start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Observation end date (YYYY-MM-DD)")
    args = parser.parse_args(argv)

    cfg = load_fed_source_config(args.config)
    src = FedDataSource(cfg)
    df = src.fetch_fred_series_raw(start_date=args.start_date, end_date=args.end_date)
    print(f"[fed_data_source] Pulled {len(df)} rows x {df.shape[1] if not df.empty else 0} series.")


if __name__ == "__main__":
    main()
