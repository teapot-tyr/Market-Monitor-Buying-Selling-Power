from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


def parse_iso_date(value: Optional[str], field_name: str = "date") -> Optional[dt.date]:
    """Validate and parse an optional YYYY-MM-DD date string."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Config field '{field_name}' must be a YYYY-MM-DD string or null, got {type(value).__name__}."
        )
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Config field '{field_name}' must be formatted as YYYY-MM-DD, got {value!r}."
        ) from exc


def effective_end_date(end_date: Optional[str]) -> str:
    """Resolve an optional YYYY-MM-DD end date, defaulting to today."""
    if end_date and str(end_date).strip():
        return pd.Timestamp(end_date).strftime("%Y-%m-%d")
    return dt.date.today().strftime("%Y-%m-%d")


@dataclass(frozen=True)
class UpdatePlan:
    """Resolved execution plan for a sub-module or data source."""

    action: str  # "fresh", "incremental", or "skip"
    fetch_start: Optional[dt.date]
    fetch_end: dt.date
    latest_existing_date: Optional[dt.date]
    reason: str


def inspect_previous_output(
    file_path: Optional[str],
    date_col: str = "Date",
) -> Tuple[bool, Optional[dt.date]]:
    """
    Check whether a previous output CSV exists and return its most recent valid date.

    Returns (exists_with_records, latest_date).
    """
    if not file_path:
        return False, None
    path = Path(file_path)
    if not path.is_file():
        return False, None

    try:
        header = pd.read_csv(path, nrows=0)
        target_col = date_col if date_col in header.columns else header.columns[0]
        df = pd.read_csv(path, usecols=[target_col])
    except Exception:
        return False, None

    if df.empty:
        return False, None

    parsed = pd.to_datetime(df[target_col], errors="coerce").dropna()
    if parsed.empty:
        return False, None

    return True, parsed.max().date()


def resolve_update_window(
    start_date: Optional[str],
    end_date: Optional[str],
    file_exists: bool,
    latest_existing_date: Optional[dt.date],
    today: Optional[dt.date] = None,
) -> UpdatePlan:
    """
    Decide whether to run a fresh load, incremental update, or skip loading.

    - If previous file is missing or unreadable -> fresh load [start_date, end_date].
    - If file exists and latest_existing_date >= end_date -> skip loading.
    - Otherwise -> incremental load starting after latest_existing_date up to end_date.
    """
    ref_today = today or dt.date.today()
    cfg_start = parse_iso_date(start_date, "start_date")
    cfg_end = parse_iso_date(end_date, "end_date") or ref_today

    if not file_exists or latest_existing_date is None:
        return UpdatePlan(
            action="fresh",
            fetch_start=cfg_start,
            fetch_end=cfg_end,
            latest_existing_date=None,
            reason="Previous output missing or not found; running fresh load.",
        )

    if latest_existing_date >= cfg_end:
        return UpdatePlan(
            action="skip",
            fetch_start=None,
            fetch_end=cfg_end,
            latest_existing_date=latest_existing_date,
            reason=(
                f"Existing output already up to date (latest={latest_existing_date} >= "
                f"end_date={cfg_end})."
            ),
        )

    next_needed = latest_existing_date + dt.timedelta(days=1)
    fetch_start = next_needed
    if fetch_start > cfg_end:
        return UpdatePlan(
            action="skip",
            fetch_start=None,
            fetch_end=cfg_end,
            latest_existing_date=latest_existing_date,
            reason=f"Computed fetch_start ({fetch_start}) > fetch_end ({cfg_end}); skipping.",
        )

    skipped_note = (
        f" (skipping already-loaded {cfg_start}..{latest_existing_date})"
        if cfg_start is not None and latest_existing_date >= cfg_start
        else ""
    )
    return UpdatePlan(
        action="incremental",
        fetch_start=fetch_start,
        fetch_end=cfg_end,
        latest_existing_date=latest_existing_date,
        reason=f"Updating from {fetch_start} to {cfg_end}{skipped_note}.",
    )


def plan_output(
    start_date: Optional[str],
    end_date: Optional[str],
    prev_path: Optional[str],
    date_col: str = "Date",
) -> UpdatePlan:
    """Inspect a previous output file and resolve its fresh/incremental/skip UpdatePlan."""
    exists, latest = inspect_previous_output(prev_path, date_col=date_col)
    return resolve_update_window(
        start_date=start_date,
        end_date=end_date,
        file_exists=exists,
        latest_existing_date=latest,
    )


def compute_fetch_window(
    start_date: Optional[str],
    end_date: Optional[str],
    plans: Iterable[UpdatePlan],
    warmup_days: int = 0,
) -> Tuple[Optional[str], str]:
    """Compute fetch_start (including warmup for incremental runs) and fetch_end across plans."""
    needed = [p for p in plans if p.action != "skip"]
    fetch_starts = [p.fetch_start for p in needed if p.fetch_start is not None]
    fetch_ends = [p.fetch_end for p in needed if p.fetch_end is not None]
    min_start = min(fetch_starts) if fetch_starts else None
    max_end = max(fetch_ends) if fetch_ends else None

    if min_start is not None and any(p.action == "incremental" for p in needed):
        resolved_start: Optional[str] = (
            min_start - dt.timedelta(days=max(0, int(warmup_days)))
        ).strftime("%Y-%m-%d")
    elif min_start is not None:
        resolved_start = min_start.strftime("%Y-%m-%d")
    else:
        resolved_start = start_date

    resolved_end = max_end.strftime("%Y-%m-%d") if max_end is not None else effective_end_date(end_date)
    return resolved_start, resolved_end


def filter_frame_by_date_index(
    df: pd.DataFrame,
    start_bound: Optional[dt.date],
    end_bound: Optional[dt.date],
) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    dates = pd.to_datetime(df.index).date
    mask = pd.Series(True, index=df.index)
    if start_bound is not None:
        mask &= dates >= start_bound
    if end_bound is not None:
        mask &= dates <= end_bound
    return df.loc[mask]


def filter_long_df_by_date_col(
    df: pd.DataFrame,
    start_bound: Optional[dt.date],
    end_bound: Optional[dt.date],
    date_col: str = "Date",
) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    dates = pd.to_datetime(df[date_col]).dt.date
    mask = pd.Series(True, index=df.index)
    if start_bound is not None:
        mask &= dates >= start_bound
    if end_bound is not None:
        mask &= dates <= end_bound
    return df.loc[mask].copy()


def align_blocks_to_index(
    sources: List[Tuple[Optional[pd.DataFrame], str, bool]],
    target_index: pd.DatetimeIndex,
    index_name: str = "Date",
) -> pd.DataFrame:
    """Align, optional forward-fill, and prefix source blocks onto target_index."""
    if target_index.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name=index_name))
    blocks: List[pd.DataFrame] = []
    for src, prefix, should_ffill in sources:
        if src is None or src.empty:
            continue
        if should_ffill:
            aligned = (
                src.reindex(target_index.union(src.index))
                .sort_index()
                .ffill()
                .reindex(target_index)
            )
        else:
            aligned = src.reindex(target_index)
        if prefix:
            aligned = aligned.rename(
                columns={
                    col: f"{prefix}_{col}"
                    for col in aligned.columns
                    if not col.startswith(f"{prefix}_")
                }
            )
        blocks.append(aligned)
    if not blocks:
        return pd.DataFrame(index=target_index)
    out = pd.concat(blocks, axis=1)
    out = out.loc[:, ~out.columns.duplicated(keep="last")]
    out.index.name = index_name
    return out.sort_index()


def slice_fred_group(
    fred_df: pd.DataFrame,
    col_group: Iterable[str],
    prefix: str = "fred",
) -> pd.DataFrame:
    """Slice a column subset from a FRED frame using only its own non-empty date index."""
    if fred_df is None or fred_df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    allowed = set(col_group)
    cols = [c for c in fred_df.columns if c in allowed]
    if not cols:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    part = fred_df[cols].dropna(how="all")
    if part.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    return align_blocks_to_index([(part, prefix, True)], part.index)


def merge_and_save_panel_csv(
    new_panel: pd.DataFrame,
    out_path: str,
    existing_path: Optional[str] = None,
    index_name: str = "Date",
) -> pd.DataFrame:
    """Merge Date-indexed panel rows with an existing CSV when present and write to disk."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    new_clean = new_panel.copy()
    if not new_clean.empty:
        new_clean.index = pd.to_datetime(new_clean.index).tz_localize(None).normalize()
    new_clean.index.name = index_name

    if existing_path and Path(existing_path).is_file():
        old_df = pd.read_csv(existing_path, index_col=0, parse_dates=True)
        old_df.index = pd.to_datetime(old_df.index).tz_localize(None).normalize()
        old_df.index.name = index_name
        if new_clean.empty:
            combined = old_df.sort_index()
        else:
            combined = pd.concat([old_df, new_clean], axis=0)
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = new_clean.sort_index()

    combined.to_csv(target)
    return combined


def merge_and_write_long_csv(
    new_df: Optional[pd.DataFrame],
    out_path: str,
    existing_path: Optional[str] = None,
    date_col: str = "Date",
    key_cols: Tuple[str, ...] = ("Date", "ticker"),
) -> pd.DataFrame:
    """Merge long-format output rows with existing CSV when present, dedup by key_cols, and write."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []
    if existing_path and Path(existing_path).is_file():
        old_df = pd.read_csv(existing_path)
        if not old_df.empty and date_col in old_df.columns:
            old_df[date_col] = pd.to_datetime(old_df[date_col]).dt.strftime("%Y-%m-%d")
            frames.append(old_df)
    if new_df is not None and not new_df.empty:
        clean = new_df.copy()
        clean[date_col] = pd.to_datetime(clean[date_col]).dt.strftime("%Y-%m-%d")
        frames.append(clean)
    if not frames:
        empty_out = new_df.copy() if new_df is not None else pd.DataFrame()
        empty_out.to_csv(target, index=False)
        return empty_out
    combined = pd.concat(frames, ignore_index=True)
    valid_keys = [c for c in key_cols if c in combined.columns]
    if valid_keys:
        combined = combined.drop_duplicates(subset=valid_keys, keep="last")
        combined = combined.sort_values(valid_keys).reset_index(drop=True)
    combined.to_csv(target, index=False)
    return combined


def save_or_load_date_csv(
    df: Optional[pd.DataFrame],
    plan: UpdatePlan,
    out_path: Optional[str],
    prev_path: Optional[str],
) -> pd.DataFrame:
    """Incrementally merge/write a Date-indexed output CSV or load previous rows when skipped."""
    if plan.action != "skip" and out_path:
        sliced = filter_frame_by_date_index(df, plan.fetch_start, plan.fetch_end)
        return merge_and_save_panel_csv(
            new_panel=sliced,
            out_path=out_path,
            existing_path=prev_path,
        )
    if prev_path and Path(prev_path).is_file():
        return pd.read_csv(prev_path, index_col=0)
    return pd.DataFrame()


def save_or_load_long_csv(
    df: Optional[pd.DataFrame],
    plan: UpdatePlan,
    out_path: Optional[str],
    prev_path: Optional[str],
    date_col: str = "Date",
    key_cols: Tuple[str, ...] = ("Date", "ticker"),
) -> pd.DataFrame:
    """Incrementally merge/write a long-format output CSV or load previous rows when skipped."""
    if plan.action != "skip" and out_path:
        sliced = filter_long_df_by_date_col(
            df, plan.fetch_start, plan.fetch_end, date_col=date_col
        )
        return merge_and_write_long_csv(
            new_df=sliced,
            out_path=out_path,
            existing_path=prev_path,
            date_col=date_col,
            key_cols=key_cols,
        )
    if prev_path and Path(prev_path).is_file():
        return pd.read_csv(prev_path)
    return pd.DataFrame()
