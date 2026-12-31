from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests

from data_source_tool.cftc_data_pull import CFTCDataPull, load_cftc_source_config
from util.updating_utils import (
    filter_long_df_by_date_col,
    inspect_previous_output,
    resolve_update_window,
)


@dataclass(frozen=True)
class CFTCContractSpec:
    """Metadata specification for a CFTC futures contract keyed by 6-char contract market code."""

    report_type: str  # "TFF" or "Disaggregated"
    asset_group: str
    asset: str
    cftc_contract_market_code: str
    exchange_ticker: str
    market_name: str
    notes: str = ""
    optional: bool = False


VALID_REPORT_TYPES = {"TFF", "Disaggregated"}


def _build_contract_spec(item: Dict[str, Any], default_report_type: Optional[str] = None) -> CFTCContractSpec:
    if not isinstance(item, dict):
        raise ValueError(f"CFTC contract entry must be a JSON object, got {type(item).__name__}.")
    report_type = str(item.get("report_type") or default_report_type or "").strip()
    if report_type not in VALID_REPORT_TYPES:
        raise ValueError(
            f"Contract 'report_type' must be one of {sorted(VALID_REPORT_TYPES)}, got {report_type!r}."
        )
    code = str(item.get("cftc_contract_market_code") or "").strip().upper()
    if not code:
        raise ValueError("Contract 'cftc_contract_market_code' is required.")
    return CFTCContractSpec(
        report_type=report_type,
        asset_group=str(item.get("asset_group", "")).strip() or "Other",
        asset=str(item.get("asset", "")).strip() or code,
        cftc_contract_market_code=code,
        exchange_ticker=str(item.get("exchange_ticker") or code).strip().upper(),
        market_name=str(item.get("market_name", "")).strip(),
        notes=str(item.get("notes", "")).strip(),
        optional=bool(item.get("optional", False)),
    )


def parse_cftc_contracts(raw_contracts: Any) -> Tuple[CFTCContractSpec, ...]:
    """
    Parse CFTC contract specs from JSON config.

    Supports either:
    - grouped dict: {"TFF": [...], "Disaggregated": [...]}
    - flat list: [{"report_type": "TFF", ...}, ...]
    """
    if raw_contracts is None:
        return ()

    specs: List[CFTCContractSpec] = []
    if isinstance(raw_contracts, dict):
        for report_type, entries in raw_contracts.items():
            rt = str(report_type).strip()
            if rt not in VALID_REPORT_TYPES:
                raise ValueError(
                    f"Unknown report_type key {rt!r} in 'contracts'. Valid: {sorted(VALID_REPORT_TYPES)}"
                )
            if not isinstance(entries, list):
                raise ValueError(f"'contracts.{rt}' must be a list of contract objects.")
            for entry in entries:
                specs.append(_build_contract_spec(entry, default_report_type=rt))
    elif isinstance(raw_contracts, list):
        for entry in raw_contracts:
            specs.append(_build_contract_spec(entry))
    else:
        raise ValueError("'contracts' must be a dict keyed by report type or a list of contract objects.")

    return tuple(specs)


def load_cftc_contract_mapping(
    mapping_path: Union[str, Path],
    config_dir: Optional[Path] = None,
) -> Tuple[CFTCContractSpec, ...]:
    """Load contract metadata mapping rules from a dedicated JSON file."""
    raw_path = Path(mapping_path)
    candidates = [raw_path]
    if config_dir is not None and not raw_path.is_absolute():
        candidates.append(config_dir / raw_path)
    if not raw_path.is_absolute():
        candidates.append(Path("data_source_tool") / raw_path)

    resolved: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(
            f"CFTC contract mapping JSON file not found: {mapping_path!r}"
        )
    with resolved.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_cftc_contracts(payload)


def load_cftc_config_from_json(
    json_path: Union[str, Path],
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
) -> "CFTCCOTConfig":
    """Load a standalone CFTCCOTConfig from a pipeline JSON file's 'cftc_cot_monitor' block."""
    from config_parser import load_json_config, parse_cftc_cot_config, to_cftc_cot_config

    path = Path(json_path)
    payload = load_json_config(path)
    raw = payload.get("cftc_cot_monitor", payload) if isinstance(payload, dict) else {}
    block_cfg = parse_cftc_cot_config(raw, config_dir=path.parent)
    if output_dir_override:
        block_cfg.output_dir = output_dir_override
        block_cfg.long_output_path = Path(output_dir_override, "cftc_cot_positioning_long.csv").as_posix()
        block_cfg.wide_output_path = Path(output_dir_override, "cftc_cot_positioning_wide.csv").as_posix()
    return to_cftc_cot_config(
        block_cfg,
        start_date_override=start_date_override,
        end_date_override=end_date_override,
    )


@dataclass(frozen=True)
class ParticipantSpec:
    """Participant category column mapping and positioning flag metadata."""

    participant_type: str
    positioning_flag: str  # "speculative", "non_speculative", "dealer", "swap_dealer"
    long_cols: Tuple[str, ...]
    short_cols: Tuple[str, ...]
    spread_cols: Tuple[str, ...] = ()


PARTICIPANT_SPECS: Dict[str, Tuple[ParticipantSpec, ...]] = {
    "TFF": (
        ParticipantSpec(
            participant_type="leveraged_money",
            positioning_flag="speculative",
            long_cols=("lev_money_positions_long", "lev_money_positions_long_all"),
            short_cols=("lev_money_positions_short", "lev_money_positions_short_all"),
            spread_cols=("lev_money_positions_spread", "lev_money_positions_spread_all"),
        ),
        ParticipantSpec(
            participant_type="asset_manager",
            positioning_flag="non_speculative",
            long_cols=("asset_mgr_positions_long", "asset_mgr_positions_long_all"),
            short_cols=("asset_mgr_positions_short", "asset_mgr_positions_short_all"),
            spread_cols=("asset_mgr_positions_spread", "asset_mgr_positions_spread_all"),
        ),
        ParticipantSpec(
            participant_type="dealer",
            positioning_flag="dealer",
            long_cols=("dealer_positions_long_all", "dealer_positions_long"),
            short_cols=("dealer_positions_short_all", "dealer_positions_short"),
            spread_cols=("dealer_positions_spread_all", "dealer_positions_spread"),
        ),
    ),
    "Disaggregated": (
        ParticipantSpec(
            participant_type="managed_money",
            positioning_flag="speculative",
            long_cols=("m_money_positions_long_all", "m_money_positions_long"),
            short_cols=("m_money_positions_short_all", "m_money_positions_short"),
            spread_cols=("m_money_positions_spread", "m_money_positions_spread_all"),
        ),
        ParticipantSpec(
            participant_type="producer_merchant",
            positioning_flag="non_speculative",
            long_cols=("prod_merc_positions_long", "prod_merc_positions_long_all"),
            short_cols=("prod_merc_positions_short", "prod_merc_positions_short_all"),
            spread_cols=(),
        ),
        ParticipantSpec(
            participant_type="swap_dealer",
            positioning_flag="swap_dealer",
            long_cols=("swap_positions_long_all", "swap_positions_long"),
            short_cols=("swap__positions_short_all", "swap_positions_short_all"),
            spread_cols=("swap__positions_spread_all", "swap_positions_spread_all"),
        ),
    ),
}

TFF_SELECT_COLS: Tuple[str, ...] = (
    "cftc_contract_market_code",
    "report_date_as_yyyy_mm_dd",
    "market_and_exchange_names",
    "open_interest_all",
    "lev_money_positions_long",
    "lev_money_positions_short",
    "lev_money_positions_spread",
    "asset_mgr_positions_long",
    "asset_mgr_positions_short",
    "asset_mgr_positions_spread",
    "dealer_positions_long_all",
    "dealer_positions_short_all",
    "dealer_positions_spread_all",
)

DISAGGREGATED_SELECT_COLS: Tuple[str, ...] = (
    "cftc_contract_market_code",
    "report_date_as_yyyy_mm_dd",
    "market_and_exchange_names",
    "open_interest_all",
    "m_money_positions_long_all",
    "m_money_positions_short_all",
    "m_money_positions_spread",
    "prod_merc_positions_long",
    "prod_merc_positions_short",
    "swap_positions_long_all",
    "swap__positions_short_all",
    "swap__positions_spread_all",
)

BASE_LONG_OUTPUT_COLUMNS: Tuple[str, ...] = (
    "Date",
    "report_type",
    "asset_group",
    "asset",
    "exchange_ticker",
    "cftc_contract_market_code",
    "market_and_exchange_names",
    "participant_type",
    "positioning_flag",
    "is_speculative",
    "long_positions",
    "short_positions",
    "spread_positions",
    "open_interest",
    "net_positions",
    "net_pct_oi",
)


def sentiment_column_names(cot_rolling_weeks: int) -> Tuple[str, str]:
    """Return dynamic column names for COT sentiment index and its rolling z-score."""
    window = max(2, int(cot_rolling_weeks))
    return (
        f"cot_sentiment_index_{window}w",
        f"sentiment_index_zscore_{window}w",
    )


@dataclass
class CFTCCOTConfig:
    """Configuration for fetching and normalizing CFTC Socrata COT positioning data."""

    start_date: str = "2005-01-01"
    end_date: Optional[str] = None
    tff_dataset_id: str = ""
    disaggregated_dataset_id: str = ""
    base_url: str = ""
    report_types: Tuple[str, ...] = ("TFF", "Disaggregated")
    include_optional_contracts: bool = True
    tff_codes: Optional[Tuple[str, ...]] = None
    disaggregated_codes: Optional[Tuple[str, ...]] = None
    contract_mapping_path: Optional[str] = None
    contracts: Tuple[CFTCContractSpec, ...] = ()
    cot_sentiment_index_rolling_weeks: int = 156
    cot_min_periods: int = 52
    zscore_ddof: int = 0
    page_size: int = 50000
    request_timeout: int = 30
    max_retries: int = 3
    cftc_source_config_path: Optional[str] = "data_source_tool/cftc_source_config.json"
    previous_output_path: Optional[str] = None
    output_dir: str = "outputs"
    long_output_path: Optional[str] = None
    wide_output_path: Optional[str] = None
    user_agent: str = "Mozilla/5.0 (compatible; CFTCCOTMonitor/1.0)"


def _first_present_series(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _clean_contract_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


class CFTCCOTMonitor:
    """Standalone monitor for CFTC TFF and Disaggregated futures positioning via Socrata."""

    def __init__(self, config: Optional[CFTCCOTConfig] = None):
        self.config = config or CFTCCOTConfig()

    def _get_data_pull(self) -> CFTCDataPull:
        src_cfg = load_cftc_source_config(
            self.config.cftc_source_config_path
            if (self.config.cftc_source_config_path and Path(self.config.cftc_source_config_path).is_file())
            else None,
            overrides={
                "base_url": self.config.base_url or None,
                "tff_dataset_id": self.config.tff_dataset_id or None,
                "disaggregated_dataset_id": self.config.disaggregated_dataset_id or None,
                "page_size": self.config.page_size,
                "request_timeout": self.config.request_timeout,
                "max_retries": self.config.max_retries,
                "user_agent": self.config.user_agent,
            },
        )
        return CFTCDataPull(src_cfg)

    def sentiment_columns(self) -> Tuple[str, str]:
        return sentiment_column_names(self.config.cot_sentiment_index_rolling_weeks)

    def long_output_columns(self) -> Tuple[str, ...]:
        return BASE_LONG_OUTPUT_COLUMNS + self.sentiment_columns()

    def active_contracts(self) -> List[CFTCContractSpec]:
        """Return active contract specs from mapping + configured TFF/Disaggregated code lists."""
        catalog: List[CFTCContractSpec] = list(self.config.contracts)
        if not catalog and self.config.contract_mapping_path:
            catalog = list(load_cftc_contract_mapping(self.config.contract_mapping_path))

        enabled_reports = set(self.config.report_types)
        code_filters: Dict[str, Optional[Tuple[str, ...]]] = {
            "TFF": (
                tuple(c.strip().upper() for c in self.config.tff_codes if c.strip())
                if self.config.tff_codes is not None
                else None
            ),
            "Disaggregated": (
                tuple(c.strip().upper() for c in self.config.disaggregated_codes if c.strip())
                if self.config.disaggregated_codes is not None
                else None
            ),
        }

        if not catalog and all(v is None for v in code_filters.values()):
            raise ValueError(
                "No CFTC contracts or contract codes configured. Set 'contract_mapping_path' and/or "
                "'tff_codes' / 'disaggregated_codes' in your JSON config."
            )

        by_rt_code: Dict[Tuple[str, str], CFTCContractSpec] = {
            (spec.report_type, spec.cftc_contract_market_code.strip().upper()): spec
            for spec in catalog
        }

        selected: List[CFTCContractSpec] = []
        for report_type in self.config.report_types:
            if report_type not in enabled_reports:
                continue
            codes = code_filters.get(report_type)
            if codes is None:
                for spec in catalog:
                    if spec.report_type != report_type:
                        continue
                    if spec.optional and not self.config.include_optional_contracts:
                        continue
                    selected.append(spec)
                continue

            seen: set = set()
            for code in codes:
                if code in seen:
                    continue
                seen.add(code)
                spec = by_rt_code.get((report_type, code))
                if spec is None:
                    print(
                        f"[WARN] CFTC {report_type} code {code!r} not found in contract mapping; "
                        "using code as fallback ticker/asset."
                    )
                    spec = CFTCContractSpec(
                        report_type=report_type,
                        asset_group="Unmapped",
                        asset=code,
                        cftc_contract_market_code=code,
                        exchange_ticker=code,
                        market_name="",
                    )
                elif spec.optional and not self.config.include_optional_contracts:
                    continue
                selected.append(spec)
        return selected

    def _dataset_meta(self, report_type: str) -> Tuple[str, Tuple[str, ...]]:
        pull_cfg = self._get_data_pull().config
        if report_type == "TFF":
            return (self.config.tff_dataset_id or pull_cfg.tff_dataset_id), TFF_SELECT_COLS
        if report_type == "Disaggregated":
            return (
                self.config.disaggregated_dataset_id or pull_cfg.disaggregated_dataset_id
            ), DISAGGREGATED_SELECT_COLS
        raise ValueError(f"Unsupported CFTC report_type: {report_type!r}")

    def fetch_socrata_dataset(
        self,
        dataset_id: str,
        codes: Sequence[str],
        select_cols: Sequence[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query a CFTC Socrata dataset with contract-code filter and pagination via CFTCDataPull."""
        puller = self._get_data_pull()
        if self.config.base_url:
            puller.config.base_url = self.config.base_url
        puller.config.page_size = self.config.page_size
        puller.config.request_timeout = self.config.request_timeout
        puller.config.max_retries = self.config.max_retries

        tff_id = self.config.tff_dataset_id or puller.config.tff_dataset_id
        disagg_id = self.config.disaggregated_dataset_id or puller.config.disaggregated_dataset_id
        eff_base_url = self.config.base_url or puller.config.base_url
        report_type = "TFF" if (dataset_id and dataset_id == tff_id) else "Disaggregated"
        if dataset_id not in {tff_id, disagg_id}:
            # Ad-hoc dataset_id passed directly (e.g. unit tests) -> direct query without overwriting default IDs
            clean_codes = [str(c).strip() for c in codes if str(c).strip()]
            if not clean_codes:
                return pd.DataFrame(columns=list(select_cols))
            in_clause = ",".join(f"'{code}'" for code in clean_codes)
            where_parts = [f"cftc_contract_market_code in ({in_clause})"]
            if start_date:
                where_parts.append(f"report_date_as_yyyy_mm_dd >= '{start_date.strip()}T00:00:00.000'")
            eff_end = end_date.strip() if (end_date and str(end_date).strip()) else dt.date.today().isoformat()
            where_parts.append(f"report_date_as_yyyy_mm_dd <= '{eff_end}T23:59:59.999'")
            where_clause = " AND ".join(where_parts)
            url = f"{eff_base_url.rstrip('/')}/{dataset_id}.json"
            page_size = max(1, int(self.config.page_size))
            offset = 0
            rows: List[Dict[str, object]] = []
            while True:
                batch = puller._get_json_with_retry(
                    url,
                    params={
                        "$select": ",".join(select_cols),
                        "$where": where_clause,
                        "$order": "cftc_contract_market_code ASC, report_date_as_yyyy_mm_dd ASC",
                        "$limit": page_size,
                        "$offset": offset,
                    },
                )
                if not batch:
                    break
                rows.extend(batch)
                if len(batch) < page_size:
                    break
                offset += len(batch)
            return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(select_cols))

        return puller.fetch_report_raw(
            report_type=report_type,
            select_cols=select_cols,
            contract_codes=codes,
            start_date=start_date or "2005-01-01",
            end_date=end_date,
        )

    def normalize_raw_rows(
        self,
        raw_df: pd.DataFrame,
        report_type: str,
        contracts: Iterable[CFTCContractSpec],
    ) -> pd.DataFrame:
        """Normalize raw Socrata rows into per-(Date, contract_code, participant) positioning rows."""
        out_cols = list(self.long_output_columns())
        cot_col, z_col = self.sentiment_columns()
        if raw_df is None or raw_df.empty:
            return pd.DataFrame(columns=out_cols)

        contract_map = {
            spec.cftc_contract_market_code.strip().upper(): spec
            for spec in contracts
            if spec.report_type == report_type
        }
        if not contract_map:
            return pd.DataFrame(columns=out_cols)

        df = raw_df.copy()
        df["_join_code"] = _clean_contract_code(df["cftc_contract_market_code"])
        df = df[df["_join_code"].isin(contract_map)].copy()
        if df.empty:
            return pd.DataFrame(columns=out_cols)

        df["Date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], errors="coerce").dt.strftime("%Y-%m-%d")
        df = df.dropna(subset=["Date"]).copy()
        df["open_interest"] = _first_present_series(df, ("open_interest_all",))
        oi_denom = df["open_interest"].replace(0.0, np.nan)

        specs_list = [contract_map[code] for code in df["_join_code"]]
        base_meta = pd.DataFrame(
            {
                "Date": df["Date"].values,
                "report_type": report_type,
                "asset_group": [s.asset_group for s in specs_list],
                "asset": [s.asset for s in specs_list],
                "exchange_ticker": [s.exchange_ticker for s in specs_list],
                "cftc_contract_market_code": [s.cftc_contract_market_code for s in specs_list],
                "market_and_exchange_names": (
                    df["market_and_exchange_names"].astype(str).values
                    if "market_and_exchange_names" in df.columns
                    else [s.market_name for s in specs_list]
                ),
                "open_interest": df["open_interest"].values,
            },
            index=df.index,
        )

        participant_frames: List[pd.DataFrame] = []
        for p_spec in PARTICIPANT_SPECS[report_type]:
            long_s = _first_present_series(df, p_spec.long_cols)
            short_s = _first_present_series(df, p_spec.short_cols)
            spread_s = (
                _first_present_series(df, p_spec.spread_cols)
                if p_spec.spread_cols
                else pd.Series(np.nan, index=df.index, dtype="float64")
            )
            net_s = long_s - short_s
            net_pct_oi_s = net_s / oi_denom

            part_df = base_meta.copy()
            part_df["participant_type"] = p_spec.participant_type
            part_df["positioning_flag"] = p_spec.positioning_flag
            part_df["is_speculative"] = p_spec.positioning_flag == "speculative"
            part_df["long_positions"] = long_s.values
            part_df["short_positions"] = short_s.values
            part_df["spread_positions"] = spread_s.values
            part_df["net_positions"] = net_s.values
            part_df["net_pct_oi"] = net_pct_oi_s.values
            part_df[cot_col] = np.nan
            part_df[z_col] = np.nan
            participant_frames.append(part_df)

        out = pd.concat(participant_frames, ignore_index=True)
        out = out.drop_duplicates(
            subset=["Date", "cftc_contract_market_code", "participant_type"],
            keep="last",
        )
        return out.loc[:, out_cols].sort_values(
            ["Date", "report_type", "cftc_contract_market_code", "participant_type"]
        ).reset_index(drop=True)

    def compute_rolling_metrics(self, long_df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling COT sentiment index (0-100) and Z-score for speculative rows only."""
        out_cols = list(self.long_output_columns())
        cot_col, z_col = self.sentiment_columns()
        if long_df is None or long_df.empty:
            return pd.DataFrame(columns=out_cols)

        df = long_df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["net_positions"] = pd.to_numeric(df["net_positions"], errors="coerce")
        df["open_interest"] = pd.to_numeric(df["open_interest"], errors="coerce")
        df["net_pct_oi"] = df["net_positions"] / df["open_interest"].replace(0.0, np.nan)
        df["is_speculative"] = df["positioning_flag"].astype(str) == "speculative"
        df[cot_col] = np.nan
        df[z_col] = np.nan

        df = df.sort_values(
            ["cftc_contract_market_code", "participant_type", "Date"]
        ).reset_index(drop=True)

        window = max(2, int(self.config.cot_sentiment_index_rolling_weeks))
        min_periods = max(2, min(window, int(self.config.cot_min_periods)))
        ddof = max(0, int(self.config.zscore_ddof))

        spec_mask = df["is_speculative"]
        if spec_mask.any():
            spec_df = df.loc[spec_mask]
            grouped = spec_df.groupby(
                ["cftc_contract_market_code", "participant_type"], sort=False
            )["net_positions"]

            roll_min = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).min())
            roll_max = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).max())
            span = (roll_max - roll_min).replace(0.0, np.nan)
            cot_idx = 100.0 * (spec_df["net_positions"] - roll_min) / span

            roll_mean = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
            roll_std = grouped.transform(
                lambda s: s.rolling(window, min_periods=min_periods).std(ddof=ddof)
            ).replace(0.0, np.nan)
            z_score = (spec_df["net_positions"] - roll_mean) / roll_std

            df.loc[spec_mask, cot_col] = cot_idx.values
            df.loc[spec_mask, z_col] = z_score.values

        return df.loc[:, out_cols].sort_values(
            ["Date", "report_type", "cftc_contract_market_code", "participant_type"]
        ).reset_index(drop=True)

    def build_wide_panel(self, long_df: pd.DataFrame) -> pd.DataFrame:
        """Pivot normalized long positioning data into a Date-indexed wide feature panel."""
        if long_df is None or long_df.empty:
            out = pd.DataFrame()
            out.index.name = "Date"
            return out

        cot_col, z_col = self.sentiment_columns()
        df = long_df.copy()
        df["ticker_key"] = df["exchange_ticker"].astype(str).str.strip().str.lower()

        # Contract-level open interest (one series per ticker)
        oi_pivot = (
            df.drop_duplicates(subset=["Date", "ticker_key"], keep="last")
            .pivot(index="Date", columns="ticker_key", values="open_interest")
        )
        oi_pivot.columns = [f"{col}_open_interest" for col in oi_pivot.columns]

        df["series_key"] = df["ticker_key"] + "_" + df["participant_type"].astype(str)

        net_pivot = df.pivot(index="Date", columns="series_key", values="net_positions")
        net_pivot.columns = [f"{col}_net" for col in net_pivot.columns]

        pct_pivot = df.pivot(index="Date", columns="series_key", values="net_pct_oi")
        pct_pivot.columns = [f"{col}_net_pct_oi" for col in pct_pivot.columns]

        frames = [oi_pivot, net_pivot, pct_pivot]

        spec_df = df[df["positioning_flag"] == "speculative"]
        if not spec_df.empty:
            cot_pivot = spec_df.pivot(index="Date", columns="series_key", values=cot_col)
            cot_pivot.columns = [f"{col}_{cot_col}" for col in cot_pivot.columns]

            z_pivot = spec_df.pivot(index="Date", columns="series_key", values=z_col)
            z_pivot.columns = [f"{col}_{z_col}" for col in z_pivot.columns]
            frames.extend([cot_pivot, z_pivot])

        wide = pd.concat(frames, axis=1).sort_index()
        wide = wide.reindex(sorted(wide.columns), axis=1)
        wide.index.name = "Date"
        return wide

    def resolve_output_paths(self) -> Tuple[Path, Path]:
        out_dir = Path(self.config.output_dir)
        long_path = (
            Path(self.config.long_output_path)
            if self.config.long_output_path
            else out_dir / "cftc_cot_positioning_long.csv"
        )
        wide_path = (
            Path(self.config.wide_output_path)
            if self.config.wide_output_path
            else out_dir / "cftc_cot_positioning_wide.csv"
        )
        return long_path, wide_path

    def compute_cot(self) -> Dict[str, pd.DataFrame]:
        """Fetch configured CFTC datasets and compute normalized long + wide metrics."""
        contracts = self.active_contracts()
        frames: List[pd.DataFrame] = []

        for report_type in self.config.report_types:
            rt_contracts = [c for c in contracts if c.report_type == report_type]
            if not rt_contracts:
                continue
            dataset_id, select_cols = self._dataset_meta(report_type)
            codes = [c.cftc_contract_market_code for c in rt_contracts]
            raw_df = self.fetch_socrata_dataset(
                dataset_id=dataset_id,
                codes=codes,
                select_cols=select_cols,
                start_date=self.config.start_date,
                end_date=self.config.end_date,
            )
            norm_df = self.normalize_raw_rows(raw_df, report_type=report_type, contracts=rt_contracts)
            if not norm_df.empty:
                frames.append(norm_df)

        if frames:
            combined_long = pd.concat(frames, ignore_index=True)
            long_df = self.compute_rolling_metrics(combined_long)
        else:
            long_df = pd.DataFrame(columns=list(self.long_output_columns()))

        wide_df = self.build_wide_panel(long_df)
        return {"long": long_df, "wide": wide_df}

    def merge_and_save(
        self,
        new_long_df: pd.DataFrame,
        existing_long_path: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Merge derived long rows with existing CSV, recompute rolling metrics, and write long + wide CSVs."""
        long_out_path, wide_out_path = self.resolve_output_paths()
        long_out_path.parent.mkdir(parents=True, exist_ok=True)
        wide_out_path.parent.mkdir(parents=True, exist_ok=True)

        frames: List[pd.DataFrame] = []
        if existing_long_path and Path(existing_long_path).is_file():
            old_df = pd.read_csv(existing_long_path, dtype={"cftc_contract_market_code": str})
            if not old_df.empty:
                old_df["Date"] = pd.to_datetime(old_df["Date"]).dt.strftime("%Y-%m-%d")
                frames.append(old_df)

        if new_long_df is not None and not new_long_df.empty:
            clean_new = new_long_df.copy()
            clean_new["Date"] = pd.to_datetime(clean_new["Date"]).dt.strftime("%Y-%m-%d")
            frames.append(clean_new)

        if not frames:
            return pd.DataFrame(), pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["Date", "cftc_contract_market_code", "participant_type"],
            keep="last",
        )
        combined = self.compute_rolling_metrics(combined)
        combined.to_csv(long_out_path, index=False)

        wide = self.build_wide_panel(combined)
        wide.to_csv(wide_out_path)
        return combined, wide

    def run(self, save_csv: bool = True) -> Dict[str, object]:
        """Inspect previous CFTC output if configured, fetch needed rows, merge without overwriting, and save."""
        if not save_csv:
            computed = self.compute_cot()
            return {
                "status": "fresh",
                "long": computed["long"],
                "wide": computed["wide"],
                "long_rows": len(computed["long"]),
                "new_rows": len(computed["long"]),
                "wide_rows": len(computed["wide"]),
            }

        exists, latest = inspect_previous_output(self.config.previous_output_path, date_col="Date")
        plan = resolve_update_window(
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            file_exists=exists,
            latest_existing_date=latest,
        )
        print(f"[cftc_cot_monitor] Plan={plan.action} | {plan.reason}")

        if plan.action == "skip":
            return {"status": "skipped", "plan": plan}

        orig_start, orig_end = self.config.start_date, self.config.end_date
        self.config.start_date = (
            plan.fetch_start.strftime("%Y-%m-%d") if plan.fetch_start else orig_start
        )
        self.config.end_date = plan.fetch_end.strftime("%Y-%m-%d")
        try:
            results = self.compute_cot()
        finally:
            self.config.start_date, self.config.end_date = orig_start, orig_end

        new_long = filter_long_df_by_date_col(
            results.get("long"), plan.fetch_start, plan.fetch_end, date_col="Date"
        )
        long_out_path, wide_out_path = self.resolve_output_paths()
        long_merged, wide_merged = self.merge_and_save(
            new_long, existing_long_path=self.config.previous_output_path
        )
        print(
            f"[cftc_cot_monitor] Saved {long_out_path} ({len(long_merged)} rows, {len(new_long)} new) "
            f"and {wide_out_path} ({wide_merged.shape[0]} dates x {wide_merged.shape[1]} cols)."
        )
        return {
            "status": plan.action,
            "plan": plan,
            "long": long_merged,
            "wide": wide_merged,
            "long_rows": len(long_merged),
            "new_rows": len(new_long),
            "wide_rows": len(wide_merged),
        }


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and normalize CFTC TFF & Disaggregated COT positioning.")
    parser.add_argument(
        "--config",
        default="pipeline_config.sample.json",
        help="Path to JSON config file containing 'cftc_cot_monitor' options (default: pipeline_config.sample.json).",
    )
    parser.add_argument("--start-date", default=None, help="Optional override start date YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Optional override end date YYYY-MM-DD.")
    parser.add_argument("--output-dir", default=None, help="Optional override output directory.")
    parser.add_argument("--no-save", action="store_true", help="Do not write CSV outputs to disk.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    cfg = load_cftc_config_from_json(
        args.config,
        start_date_override=args.start_date,
        end_date_override=args.end_date,
        output_dir_override=args.output_dir,
    )
    monitor = CFTCCOTMonitor(cfg)
    results = monitor.run(save_csv=not args.no_save)
    if results.get("status") == "skipped":
        print("[cftc_cot_monitor] Up to date; skipped.")
    else:
        long_df = results["long"]
        wide_df = results["wide"]
        print(
            f"[cftc_cot_monitor] long={len(long_df)} rows, "
            f"wide={wide_df.shape[0]} dates x {wide_df.shape[1]} cols"
        )
        if not long_df.empty:
            print(
                f"[cftc_cot_monitor] Date range: {long_df['Date'].min()} .. {long_df['Date'].max()} | "
                f"Contracts: {long_df['cftc_contract_market_code'].nunique()}"
            )
