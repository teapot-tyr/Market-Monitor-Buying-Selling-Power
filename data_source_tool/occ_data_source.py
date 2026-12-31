from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import requests

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


DEFAULT_OCC_SOURCE_CONFIG_PATH = "data_source_tool/occ_source_config.json"
DEFAULT_OCC_OPTION_MAPPING_PATH = "data_source_tool/occ_option_mapping.json"

RAW_SNAPSHOT_COLUMNS = [
    "snapshot_date",
    "underlying",
    "product_symbol",
    "expiration_date",
    "strike",
    "cp_flag",
    "call_oi",
    "put_oi",
    "position_limit",
]


@dataclass
class OCCSourceConfig:
    """Static OCC series-search endpoint, retry, concurrency, and raw-persistence config."""

    series_search_url: str = ""
    symbol_type: str = "U"
    request_timeout: int = 25
    max_retries: int = 3
    retry_backoff_cap_sec: float = 5.0
    max_workers: int = 5
    user_agent: str = ""
    market_tz: str = "America/New_York"
    raw_output_dir: str = str(Path("inputs") / "data")
    raw_filename_template: str = "occ_series_oi_{snapshot_date}.csv.gz"
    config_path: Optional[str] = field(default=None, repr=False)


@dataclass(frozen=True)
class OCCOptionSpec:
    """Metadata specification for a monitored OCC underlying option asset."""

    underlying: str
    asset_type: str
    sub_group: str
    standard_roots: Tuple[str, ...]
    multiplier: float = 100.0
    notes: str = ""


def load_occ_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> OCCSourceConfig:
    """Load OCC source configuration from JSON and apply optional overrides."""
    defaults = OCCSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None

    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"OCC source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_OCC_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "occ_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"OCC source config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = OCCSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


def parse_occ_option_mapping(raw_mapping: Any) -> Tuple[OCCOptionSpec, ...]:
    """Parse OCC underlying option specifications from a JSON list."""
    if raw_mapping is None:
        return ()
    if not isinstance(raw_mapping, list):
        raise ValueError("OCC option mapping must be a JSON list of underlying objects.")

    specs: List[OCCOptionSpec] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_mapping):
        if not isinstance(item, dict):
            raise ValueError(f"OCC option mapping entry #{idx} must be a JSON object.")
        underlying = str(item.get("underlying") or "").strip().upper()
        if not underlying:
            raise ValueError(f"OCC option mapping entry #{idx} requires 'underlying'.")
        if underlying in seen:
            raise ValueError(f"Duplicate underlying in OCC option mapping: {underlying!r}.")
        seen.add(underlying)

        asset_type = str(item.get("asset_type") or "").strip().lower()
        if not asset_type:
            raise ValueError(f"OCC option mapping entry {underlying!r} requires 'asset_type'.")
        if not re.fullmatch(r"[a-z0-9_]+", asset_type):
            raise ValueError(
                f"OCC option mapping entry {underlying!r} has invalid 'asset_type': {asset_type!r}."
            )

        sub_group = str(item.get("sub_group") or asset_type).strip().lower()

        roots_raw = item.get("standard_roots")
        if not isinstance(roots_raw, list) or not roots_raw:
            raise ValueError(
                f"OCC option mapping entry {underlying!r} requires a non-empty 'standard_roots' list."
            )
        standard_roots = tuple(
            dict.fromkeys(str(r).strip().upper() for r in roots_raw if str(r).strip())
        )
        if not standard_roots:
            raise ValueError(
                f"OCC option mapping entry {underlying!r} has no valid entries in 'standard_roots'."
            )

        multiplier = float(item.get("multiplier", 100.0))
        if multiplier <= 0:
            raise ValueError(
                f"OCC option mapping entry {underlying!r} must have multiplier > 0, got {multiplier}."
            )

        specs.append(
            OCCOptionSpec(
                underlying=underlying,
                asset_type=asset_type,
                sub_group=sub_group,
                standard_roots=standard_roots,
                multiplier=multiplier,
                notes=str(item.get("notes") or "").strip(),
            )
        )
    return tuple(specs)


def load_occ_option_mapping(
    mapping_path: Union[str, Path],
    config_dir: Optional[Path] = None,
) -> Tuple[OCCOptionSpec, ...]:
    """Load OCC option underlying mapping specs from a JSON file."""
    raw_path = Path(mapping_path)
    candidates = [raw_path]
    if config_dir is not None and not raw_path.is_absolute():
        candidates.append(config_dir / raw_path)
    if not raw_path.is_absolute():
        candidates.append(Path(__file__).resolve().parent / raw_path)

    resolved: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(f"OCC option mapping JSON file not found: {mapping_path!r}")
    with resolved.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_occ_option_mapping(payload)


def current_market_date(market_tz: str = "America/New_York") -> dt.date:
    """Return the current calendar date in the configured market timezone."""
    if ZoneInfo is not None and market_tz:
        try:
            return dt.datetime.now(ZoneInfo(market_tz)).date()
        except Exception:
            pass
    return dt.date.today()


def _parse_int_field(raw: str) -> int:
    cleaned = raw.replace(",", "").strip()
    if not cleaned:
        return 0
    return int(cleaned)


def parse_series_search_text(
    underlying: str,
    text: str,
    snapshot_date: Union[str, dt.date],
) -> pd.DataFrame:
    """
    Parse OCC marketdata `series-search` tab-delimited text response into a DataFrame.

    Retains all roots (standard, weekly, FLEX, binary) so raw snapshots under inputs/data/
    preserve full source fidelity for downstream filtering.
    """
    snap_str = (
        snapshot_date.isoformat()
        if isinstance(snapshot_date, dt.date)
        else pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")
    )
    sym_upper = str(underlying).strip().upper()
    rows: List[Tuple[str, str, str, str, float, str, int, int, int]] = []
    in_table = False

    for line in text.splitlines():
        if not in_table:
            if line.lstrip().startswith("ProductSymbol"):
                in_table = True
            continue
        if "\t" not in line:
            continue
        parts = [p.strip() for p in line.split("\t") if p.strip() != ""]
        if len(parts) < 9:
            continue

        product_symbol = parts[0].upper()
        year_s, month_s, day_s = parts[1], parts[2], parts[3]
        int_part, dec_part = parts[4], parts[5]
        cp_flag = re.sub(r"\s+", " ", parts[6]).strip().upper()
        try:
            year, month, day = int(year_s), int(month_s), int(day_s)
            exp_date = dt.date(year, month, day).isoformat()
            strike = float(f"{int_part}.{dec_part}")
            call_oi = _parse_int_field(parts[7])
            put_oi = _parse_int_field(parts[8])
            position_limit = _parse_int_field(parts[9]) if len(parts) >= 10 else 0
        except ValueError:
            continue

        rows.append(
            (
                snap_str,
                sym_upper,
                product_symbol,
                exp_date,
                strike,
                cp_flag,
                call_oi,
                put_oi,
                position_limit,
            )
        )

    if not rows:
        return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)
    return pd.DataFrame(rows, columns=RAW_SNAPSHOT_COLUMNS)


class OCCDataPull:
    """Standalone OCC `series-search` puller managing daily raw snapshots under inputs/data/."""

    def __init__(self, config: Optional[OCCSourceConfig] = None):
        self.config = config or load_occ_source_config()
        if not self.config.series_search_url:
            raise ValueError(
                "OCCSourceConfig.series_search_url is empty; provide a valid occ_source_config.json."
            )

    def _headers(self) -> Dict[str, str]:
        return {"User-Agent": self.config.user_agent} if self.config.user_agent else {}

    def raw_snapshot_path(self, snapshot_date: Union[str, dt.date]) -> Path:
        date_str = (
            snapshot_date.isoformat()
            if isinstance(snapshot_date, dt.date)
            else pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")
        )
        return Path(self.config.raw_output_dir) / self.config.raw_filename_template.format(
            snapshot_date=date_str
        )

    def _filename_regex(self) -> re.Pattern[str]:
        escaped = re.escape(self.config.raw_filename_template)
        pattern = escaped.replace(re.escape("{snapshot_date}"), r"(?P<snapshot_date>\d{4}-\d{2}-\d{2})")
        return re.compile(rf"^{pattern}$")

    def list_available_snapshots(self) -> List[Tuple[dt.date, Path]]:
        """List archived daily raw OCC snapshot files sorted by snapshot date."""
        out_dir = Path(self.config.raw_output_dir)
        if not out_dir.is_dir():
            return []
        regex = self._filename_regex()
        found: List[Tuple[dt.date, Path]] = []
        for entry in out_dir.iterdir():
            if not entry.is_file():
                continue
            match = regex.match(entry.name)
            if not match:
                continue
            try:
                snap_dt = dt.date.fromisoformat(match.group("snapshot_date"))
            except ValueError:
                continue
            found.append((snap_dt, entry))
        found.sort(key=lambda pair: pair[0])
        return found

    def load_snapshot(self, snapshot_date: Union[str, dt.date]) -> pd.DataFrame:
        """Load an archived daily snapshot CSV from disk, or return an empty DataFrame."""
        path = self.raw_snapshot_path(snapshot_date)
        if not path.is_file():
            return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)
        df = pd.read_csv(path)
        if df.empty:
            return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"]).dt.strftime("%Y-%m-%d")
        df["expiration_date"] = pd.to_datetime(df["expiration_date"]).dt.strftime("%Y-%m-%d")
        df["underlying"] = df["underlying"].astype(str).str.strip().str.upper()
        df["product_symbol"] = df["product_symbol"].astype(str).str.strip().str.upper()
        df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
        df["call_oi"] = pd.to_numeric(df["call_oi"], errors="coerce").fillna(0).astype("int64")
        df["put_oi"] = pd.to_numeric(df["put_oi"], errors="coerce").fillna(0).astype("int64")
        if "position_limit" in df.columns:
            df["position_limit"] = (
                pd.to_numeric(df["position_limit"], errors="coerce").fillna(0).astype("int64")
            )
        else:
            df["position_limit"] = 0
        if "cp_flag" not in df.columns:
            df["cp_flag"] = ""
        return df[RAW_SNAPSHOT_COLUMNS].copy()

    def _save_snapshot(self, df: pd.DataFrame, snapshot_date: Union[str, dt.date]) -> Path:
        path = self.raw_snapshot_path(snapshot_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        if not out.empty:
            out = out.drop_duplicates(
                subset=["snapshot_date", "underlying", "product_symbol", "expiration_date", "strike"],
                keep="last",
            ).sort_values(
                ["underlying", "product_symbol", "expiration_date", "strike"]
            ).reset_index(drop=True)
        out = out[RAW_SNAPSHOT_COLUMNS] if all(c in out.columns for c in RAW_SNAPSHOT_COLUMNS) else out
        compression = "gzip" if path.suffix.lower() == ".gz" else None
        out.to_csv(path, index=False, compression=compression)
        return path

    def fetch_underlying_series(
        self,
        underlying: str,
        snapshot_date: Union[str, dt.date],
    ) -> pd.DataFrame:
        """Fetch live OCC series-search OI text for one underlying symbol with retry/backoff."""
        sym = str(underlying).strip().upper()
        params = {"symbolType": self.config.symbol_type, "symbol": sym}
        retries = max(1, int(self.config.max_retries))
        last_exc: Optional[Exception] = None

        for attempt in range(retries):
            try:
                resp = requests.get(
                    self.config.series_search_url,
                    params=params,
                    headers=self._headers(),
                    timeout=self.config.request_timeout,
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    resp.raise_for_status()
                resp.raise_for_status()
                return parse_series_search_text(sym, resp.text, snapshot_date=snapshot_date)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(min(2.0 ** attempt, float(self.config.retry_backoff_cap_sec)))

        raise RuntimeError(
            f"OCC series-search request failed for {sym} ({self.config.series_search_url}): {last_exc}"
        ) from last_exc

    def fetch_all_series(
        self,
        underlyings: Sequence[str],
        snapshot_date: Union[str, dt.date],
    ) -> pd.DataFrame:
        """Fetch live OCC series-search OI concurrently across the requested underlyings."""
        symbols = list(dict.fromkeys(str(u).strip().upper() for u in underlyings if str(u).strip()))
        if not symbols:
            return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)

        frames: List[pd.DataFrame] = []
        workers = max(1, min(int(self.config.max_workers), len(symbols)))
        if workers == 1:
            for sym in symbols:
                frames.append(self.fetch_underlying_series(sym, snapshot_date=snapshot_date))
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(self.fetch_underlying_series, sym, snapshot_date): sym
                    for sym in symbols
                }
                for future in as_completed(future_map):
                    frames.append(future.result())

        non_empty = [f for f in frames if not f.empty]
        if not non_empty:
            return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)
        return pd.concat(non_empty, ignore_index=True)

    def load_or_fetch_snapshot(
        self,
        underlyings: Sequence[str],
        snapshot_date: Union[str, dt.date],
        refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load cached raw snapshot for snapshot_date; fetch only missing underlyings (or all if refresh=True).
        """
        symbols = list(dict.fromkeys(str(u).strip().upper() for u in underlyings if str(u).strip()))
        existing = (
            pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)
            if refresh
            else self.load_snapshot(snapshot_date)
        )
        present = set(existing["underlying"].unique()) if not existing.empty else set()
        missing = symbols if refresh else [s for s in symbols if s not in present]

        if not missing:
            return existing[existing["underlying"].isin(symbols)].copy() if not existing.empty else existing

        fetched = self.fetch_all_series(missing, snapshot_date=snapshot_date)
        if not existing.empty and not fetched.empty:
            combined = pd.concat([existing, fetched], ignore_index=True)
        elif not fetched.empty:
            combined = fetched
        else:
            combined = existing

        if not combined.empty:
            self._save_snapshot(combined, snapshot_date=snapshot_date)
            return combined[combined["underlying"].isin(symbols)].copy()
        return pd.DataFrame(columns=RAW_SNAPSHOT_COLUMNS)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and archive daily OCC series-search open interest snapshots under inputs/data/."
    )
    parser.add_argument("--config", default=DEFAULT_OCC_SOURCE_CONFIG_PATH)
    parser.add_argument("--mapping", default=DEFAULT_OCC_OPTION_MAPPING_PATH)
    parser.add_argument("--symbols", nargs="*", default=None, help="Optional subset of underlyings.")
    parser.add_argument("--date", default=None, help="Snapshot date YYYY-MM-DD (default: today market TZ).")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch even if snapshot file exists.")
    return parser.parse_args()


def main() -> None:
    args = _parse_cli_args()
    src_cfg = load_occ_source_config(args.config)
    specs = load_occ_option_mapping(args.mapping)
    symbols = [s.upper() for s in args.symbols] if args.symbols else [s.underlying for s in specs]
    snap_dt = dt.date.fromisoformat(args.date) if args.date else current_market_date(src_cfg.market_tz)
    puller = OCCDataPull(src_cfg)
    df = puller.load_or_fetch_snapshot(symbols, snapshot_date=snap_dt, refresh=args.refresh)
    print(
        f"[occ_data_source] Snapshot {snap_dt.isoformat()}: "
        f"{len(df):,} rows across {df['underlying'].nunique() if not df.empty else 0} underlyings "
        f"-> {puller.raw_snapshot_path(snap_dt)}"
    )


if __name__ == "__main__":
    main()
