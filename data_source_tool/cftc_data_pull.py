from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import requests


DEFAULT_CFTC_SOURCE_CONFIG_PATH = "data_source_tool/cftc_source_config.json"


@dataclass
class CFTCSourceConfig:
    """Static Socrata API endpoint, pagination, retry, and raw-persistence config for CFTC pulls."""

    base_url: str = ""
    tff_dataset_id: str = ""
    disaggregated_dataset_id: str = ""
    page_size: int = 50000
    request_timeout: int = 30
    max_retries: int = 3
    retry_backoff_cap_sec: float = 5.0
    user_agent: str = "Mozilla/5.0 (compatible; CFTCCOTMonitor/1.0)"
    raw_output_dir: str = str(Path("inputs") / "data")
    raw_filename_template: str = "cftc_{report_type}_raw.csv"
    config_path: Optional[str] = field(default=None, repr=False)


def load_cftc_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> CFTCSourceConfig:
    """Load CFTC source configuration from JSON and apply optional overrides."""
    defaults = CFTCSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"CFTC source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_CFTC_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "cftc_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"CFTC config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = CFTCSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class CFTCDataPull:
    """Standalone Socrata CFTC COT data puller managing raw per-report CSVs under inputs/data/."""

    def __init__(self, config: Optional[CFTCSourceConfig] = None):
        self.config = config or load_cftc_source_config()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.config.user_agent})

    def _raw_csv_path(self, report_type: str) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", report_type.strip().lower()).strip("_")
        return Path(self.config.raw_output_dir) / self.config.raw_filename_template.format(
            report_type=slug
        )

    def _dataset_id(self, report_type: str) -> str:
        if report_type == "TFF":
            return self.config.tff_dataset_id
        if report_type == "Disaggregated":
            return self.config.disaggregated_dataset_id
        raise ValueError(f"Unsupported CFTC report_type: {report_type!r}")

    def _get_json_with_retry(self, url: str, params: Dict[str, object]) -> List[Dict[str, object]]:
        last_exc: Optional[Exception] = None
        retries = max(1, int(self.config.max_retries))
        for attempt in range(retries):
            try:
                resp = self.session.get(url, params=params, timeout=self.config.request_timeout)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    resp.raise_for_status()
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, list):
                    raise ValueError(f"Expected list JSON payload from {url}, got {type(payload).__name__}.")
                return payload
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(min(2.0 ** attempt, float(self.config.retry_backoff_cap_sec)))
        raise RuntimeError(f"CFTC Socrata request failed for {url}: {last_exc}") from last_exc

    def fetch_socrata_rows(
        self,
        report_type: str,
        select_cols: Sequence[str],
        contract_codes: Sequence[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query Socrata endpoint with pagination for the requested date range and contract codes."""
        if not contract_codes:
            return pd.DataFrame()

        dataset_id = self._dataset_id(report_type)
        base_url = self.config.base_url.rstrip("/")
        url = f"{base_url}/{dataset_id}.json"

        quoted_codes = ", ".join(f"'{code}'" for code in sorted(set(contract_codes)))
        clauses = [
            f"cftc_contract_market_code in ({quoted_codes})",
            f"report_date_as_yyyy_mm_dd >= '{start_date}T00:00:00.000'",
        ]
        if end_date:
            clauses.append(f"report_date_as_yyyy_mm_dd <= '{end_date}T23:59:59.999'")
        where_clause = " AND ".join(clauses)

        all_rows: List[Dict[str, object]] = []
        offset = 0
        limit = max(1, int(self.config.page_size))
        while True:
            params: Dict[str, object] = {
                "$select": ", ".join(select_cols),
                "$where": where_clause,
                "$order": "report_date_as_yyyy_mm_dd ASC, cftc_contract_market_code ASC",
                "$limit": limit,
                "$offset": offset,
            }
            batch = self._get_json_with_retry(url, params=params)
            if not batch:
                break
            all_rows.extend(batch)
            if len(batch) < limit:
                break
            offset += limit

        if not all_rows:
            return pd.DataFrame()
        return pd.DataFrame(all_rows)

    def fetch_report_raw(
        self,
        report_type: str,
        select_cols: Sequence[str],
        contract_codes: Sequence[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Pull raw Socrata rows for one report_type, checking inputs/data/cftc_<type>_raw.csv first.

        Updates the raw CSV incrementally if it exists, or creates a new file otherwise.
        """
        codes_set = {str(c).strip().upper() for c in contract_codes if str(c).strip()}
        if not codes_set:
            return pd.DataFrame()

        eff_end = end_date or dt.date.today().strftime("%Y-%m-%d")
        raw_path = self._raw_csv_path(report_type)
        existing_df = pd.DataFrame()
        if raw_path.is_file():
            try:
                existing_df = pd.read_csv(raw_path, dtype={"cftc_contract_market_code": str})
            except Exception:
                existing_df = pd.DataFrame()

        frames: List[pd.DataFrame] = []
        need_full = existing_df.empty
        if not existing_df.empty:
            existing_codes = set(
                existing_df.get("cftc_contract_market_code", pd.Series(dtype=str))
                .astype(str)
                .str.strip()
                .str.upper()
            )
            missing_codes = codes_set - existing_codes
            ex_dates = pd.to_datetime(existing_df.get("report_date_as_yyyy_mm_dd"), errors="coerce").dropna()
            if ex_dates.empty or missing_codes:
                need_full = True
            else:
                latest_ex = ex_dates.max().strftime("%Y-%m-%d")
                frames.append(existing_df)
                if eff_end > latest_ex:
                    inc_start = (ex_dates.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                    inc = self.fetch_socrata_rows(
                        report_type, select_cols, sorted(codes_set), inc_start, eff_end
                    )
                    if not inc.empty:
                        frames.append(inc)

        if need_full:
            fetched = self.fetch_socrata_rows(
                report_type, select_cols, sorted(codes_set), start_date, eff_end
            )
            frames = ([existing_df] if not existing_df.empty else []) + (
                [fetched] if not fetched.empty else []
            )

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        combined["cftc_contract_market_code"] = (
            combined["cftc_contract_market_code"].astype(str).str.strip().str.upper()
        )
        combined = combined.drop_duplicates(
            subset=["report_date_as_yyyy_mm_dd", "cftc_contract_market_code"],
            keep="last",
        )
        combined = combined.sort_values(
            ["report_date_as_yyyy_mm_dd", "cftc_contract_market_code"]
        ).reset_index(drop=True)

        existed = raw_path.is_file()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(raw_path, index=False)
        action_lbl = "Updated" if existed else "Created"
        print(f"[INFO] {action_lbl} CFTC raw CSV: {raw_path} ({len(combined)} rows)")

        dt_str = pd.to_datetime(combined["report_date_as_yyyy_mm_dd"], errors="coerce").dt.strftime("%Y-%m-%d")
        mask = (
            combined["cftc_contract_market_code"].isin(codes_set)
            & (dt_str >= start_date)
            & (dt_str <= eff_end)
        )
        return combined.loc[mask].copy().reset_index(drop=True)
