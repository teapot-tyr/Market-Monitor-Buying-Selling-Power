from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_source_tool.occ_data_source import (
    DEFAULT_OCC_OPTION_MAPPING_PATH,
    DEFAULT_OCC_SOURCE_CONFIG_PATH,
    OCCDataPull,
    OCCOptionSpec,
    current_market_date,
    load_occ_option_mapping,
    load_occ_source_config,
)
from util.updating_utils import (
    UpdatePlan,
    merge_and_write_long_csv,
    parse_iso_date,
    plan_output,
)


DEFAULT_DAILY_OUTPUT_TEMPLATE = "occ_option_daily_summary_{asset_type}.csv"
DEFAULT_EXPIRATION_OUTPUT_TEMPLATE = "occ_option_expiration_summary_{asset_type}.csv"

DAILY_SUMMARY_COLUMNS = [
    "Date",
    "underlying",
    "asset_type",
    "sub_group",
    "roots_included",
    "multiplier",
    "call_oi",
    "put_oi",
    "call_strike_notional",
    "put_strike_notional",
    "call_put_notional_ratio",
    "put_call_notional_ratio",
    "put_call_oi_ratio",
    "call_oi_wavg_strike",
    "put_oi_wavg_strike",
    "call_wall_strike",
    "call_wall_oi",
    "call_wall_notional",
    "put_wall_strike",
    "put_wall_oi",
    "put_wall_notional",
    "max_pain_strike",
    "max_pain_payout",
    "prev_date",
    "call_d_oi",
    "put_d_oi",
    "call_d_oi_pct",
    "put_d_oi_pct",
]

EXPIRATION_SUMMARY_COLUMNS = [
    "Date",
    "underlying",
    "asset_type",
    "sub_group",
    "expiration_date",
    "dte",
    "roots_included",
    "multiplier",
    "call_oi",
    "put_oi",
    "call_strike_notional",
    "put_strike_notional",
    "call_put_notional_ratio",
    "put_call_notional_ratio",
    "put_call_oi_ratio",
    "call_oi_wavg_strike",
    "put_oi_wavg_strike",
    "max_pain_strike",
    "max_pain_payout",
]


@dataclass
class OCCOptionPositioningConfig:
    """Runtime configuration for the OCC option positioning monitor."""

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    occ_source_config_path: Optional[str] = DEFAULT_OCC_SOURCE_CONFIG_PATH
    option_mapping_path: Optional[str] = DEFAULT_OCC_OPTION_MAPPING_PATH
    option_specs: Tuple[OCCOptionSpec, ...] = ()
    asset_types: Optional[Tuple[str, ...]] = None
    output_dir: str = "outputs"
    daily_filename_template: str = DEFAULT_DAILY_OUTPUT_TEMPLATE
    expiration_filename_template: str = DEFAULT_EXPIRATION_OUTPUT_TEMPLATE
    previous_output_paths: Dict[str, Dict[str, str]] = field(default_factory=dict)


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator is None or pd.isna(denominator) or float(denominator) == 0.0:
        return float("nan")
    return float(numerator) / float(denominator)


def _compute_strike_weighted_metrics(
    df: pd.DataFrame,
    multiplier: float,
) -> Dict[str, float]:
    """Compute Call vs. Put OI, strike notional, ratios, and OI-weighted avg strikes."""
    call_oi = float(df["call_oi"].sum())
    put_oi = float(df["put_oi"].sum())
    call_strike_sum = float((df["call_oi"] * df["strike"]).sum())
    put_strike_sum = float((df["put_oi"] * df["strike"]).sum())
    call_strike_notional = call_strike_sum * multiplier
    put_strike_notional = put_strike_sum * multiplier
    return {
        "call_oi": int(round(call_oi)),
        "put_oi": int(round(put_oi)),
        "call_strike_notional": call_strike_notional,
        "put_strike_notional": put_strike_notional,
        "call_put_notional_ratio": _safe_ratio(call_strike_notional, put_strike_notional),
        "put_call_notional_ratio": _safe_ratio(put_strike_notional, call_strike_notional),
        "put_call_oi_ratio": _safe_ratio(put_oi, call_oi),
        "call_oi_wavg_strike": _safe_ratio(call_strike_sum, call_oi),
        "put_oi_wavg_strike": _safe_ratio(put_strike_sum, put_oi),
    }


def _compute_max_pain(
    by_strike: pd.DataFrame,
    multiplier: float,
) -> Tuple[float, float]:
    """
    Compute Max Pain strike and minimum total intrinsic payout via the exact slope-crossing rule.

    Since total intrinsic payout Pain(S) is continuous, piecewise-linear, and convex in S,
    its slope on (S_k, S_{k+1}) is M * [sum_{i<=k}(C_i + P_i) - P_total]. The global minimum
    is reached at the first active strike where cumulative total OI >= total put OI (exact
    integer comparison; deterministic smallest-strike tie-break on flat zero-slope segments).
    """
    if by_strike is None or by_strike.empty:
        return float("nan"), float("nan")

    active = by_strike.loc[(by_strike["call_oi"] + by_strike["put_oi"]) > 0].sort_values("strike")
    if active.empty:
        return float("nan"), float("nan")

    strikes = active["strike"].to_numpy(dtype=float)
    calls = active["call_oi"].to_numpy(dtype=np.int64)
    puts = active["put_oi"].to_numpy(dtype=np.int64)

    total_put = int(puts.sum())
    cum_total = np.cumsum(calls + puts)
    idx = int(np.searchsorted(cum_total, total_put, side="left"))

    s_star = float(strikes[idx])
    call_payout = float(np.maximum(s_star - strikes, 0.0).dot(calls))
    put_payout = float(np.maximum(strikes - s_star, 0.0).dot(puts))
    return s_star, (call_payout + put_payout) * multiplier


def _filter_standard_roots(
    snapshot_df: pd.DataFrame,
    spec: OCCOptionSpec,
) -> pd.DataFrame:
    """Filter raw OCC series snapshot down to one underlying's configured standard roots."""
    if snapshot_df.empty:
        return snapshot_df
    allowed = set(spec.standard_roots)
    mask = (snapshot_df["underlying"] == spec.underlying) & (
        snapshot_df["product_symbol"].isin(allowed)
    )
    return snapshot_df.loc[mask].copy()


def compute_snapshot_summaries(
    snapshot_df: pd.DataFrame,
    specs: Sequence[OCCOptionSpec],
    snapshot_date: dt.date,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute daily underlying and daily underlying × expiration summaries from one OCC snapshot.

    Combines standard settlement types (e.g., SPX + SPXW) within each underlying and excludes
    non-standard/FLEX/binary roots not listed in `spec.standard_roots`.
    """
    date_str = snapshot_date.isoformat()
    daily_rows: List[Dict[str, Any]] = []
    exp_rows: List[Dict[str, Any]] = []

    if snapshot_df is None or snapshot_df.empty:
        return (
            pd.DataFrame(columns=DAILY_SUMMARY_COLUMNS),
            pd.DataFrame(columns=EXPIRATION_SUMMARY_COLUMNS),
        )

    for spec in specs:
        sub = _filter_standard_roots(snapshot_df, spec)
        if sub.empty:
            continue

        roots_all = "|".join(sorted(sub["product_symbol"].unique()))
        metrics = _compute_strike_weighted_metrics(sub, spec.multiplier)

        # Combine OI across expirations and settlement roots by strike for Call/Put Walls.
        by_strike = (
            sub.groupby("strike", as_index=False)[["call_oi", "put_oi"]]
            .sum()
            .sort_values("strike")
            .reset_index(drop=True)
        )

        call_wall_oi = int(by_strike["call_oi"].max()) if not by_strike.empty else 0
        if call_wall_oi > 0:
            call_wall_strike = float(by_strike.loc[by_strike["call_oi"].idxmax(), "strike"])
            call_wall_notional = call_wall_oi * call_wall_strike * spec.multiplier
        else:
            call_wall_strike = float("nan")
            call_wall_notional = float("nan")

        put_wall_oi = int(by_strike["put_oi"].max()) if not by_strike.empty else 0
        if put_wall_oi > 0:
            put_wall_strike = float(by_strike.loc[by_strike["put_oi"].idxmax(), "strike"])
            put_wall_notional = put_wall_oi * put_wall_strike * spec.multiplier
        else:
            put_wall_strike = float("nan")
            put_wall_notional = float("nan")

        max_pain_strike, max_pain_payout = _compute_max_pain(by_strike, spec.multiplier)

        daily_rows.append(
            {
                "Date": date_str,
                "underlying": spec.underlying,
                "asset_type": spec.asset_type,
                "sub_group": spec.sub_group,
                "roots_included": roots_all,
                "multiplier": spec.multiplier,
                **metrics,
                "call_wall_strike": call_wall_strike,
                "call_wall_oi": call_wall_oi,
                "call_wall_notional": call_wall_notional,
                "put_wall_strike": put_wall_strike,
                "put_wall_oi": put_wall_oi,
                "put_wall_notional": put_wall_notional,
                "max_pain_strike": max_pain_strike,
                "max_pain_payout": max_pain_payout,
                "prev_date": "",
                "call_d_oi": np.nan,
                "put_d_oi": np.nan,
                "call_d_oi_pct": np.nan,
                "put_d_oi_pct": np.nan,
            }
        )

        # Expiration summary combining settlement roots sharing the same expiration_date.
        for exp_str, exp_df in sub.groupby("expiration_date", sort=True):
            exp_dt = dt.date.fromisoformat(str(exp_str))
            exp_roots = "|".join(sorted(exp_df["product_symbol"].unique()))
            exp_metrics = _compute_strike_weighted_metrics(exp_df, spec.multiplier)
            exp_by_strike = (
                exp_df.groupby("strike", as_index=False)[["call_oi", "put_oi"]]
                .sum()
                .sort_values("strike")
                .reset_index(drop=True)
            )
            exp_mp_strike, exp_mp_payout = _compute_max_pain(exp_by_strike, spec.multiplier)
            exp_rows.append(
                {
                    "Date": date_str,
                    "underlying": spec.underlying,
                    "asset_type": spec.asset_type,
                    "sub_group": spec.sub_group,
                    "expiration_date": exp_str,
                    "dte": (exp_dt - snapshot_date).days,
                    "roots_included": exp_roots,
                    "multiplier": spec.multiplier,
                    **exp_metrics,
                    "max_pain_strike": exp_mp_strike,
                    "max_pain_payout": exp_mp_payout,
                }
            )

    daily_df = (
        pd.DataFrame(daily_rows, columns=DAILY_SUMMARY_COLUMNS)
        if daily_rows
        else pd.DataFrame(columns=DAILY_SUMMARY_COLUMNS)
    )
    exp_df_out = (
        pd.DataFrame(exp_rows, columns=EXPIRATION_SUMMARY_COLUMNS)
        if exp_rows
        else pd.DataFrame(columns=EXPIRATION_SUMMARY_COLUMNS)
    )
    return daily_df, exp_df_out


def recompute_daily_oi_deltas(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute Day-over-Day Call/Put ΔOI per underlying across a sorted merged daily panel."""
    if daily_df is None or daily_df.empty:
        return pd.DataFrame(columns=DAILY_SUMMARY_COLUMNS)

    out = daily_df.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out["call_oi"] = pd.to_numeric(out["call_oi"], errors="coerce").fillna(0).astype("int64")
    out["put_oi"] = pd.to_numeric(out["put_oi"], errors="coerce").fillna(0).astype("int64")
    out = out.sort_values(["underlying", "Date"]).reset_index(drop=True)

    grp = out.groupby("underlying", sort=False)
    prev_date = grp["Date"].shift(1)
    prev_call = grp["call_oi"].shift(1)
    prev_put = grp["put_oi"].shift(1)

    out["prev_date"] = prev_date.fillna("")
    out["call_d_oi"] = out["call_oi"] - prev_call
    out["put_d_oi"] = out["put_oi"] - prev_put
    out["call_d_oi_pct"] = np.where(
        prev_call.notna() & (prev_call != 0),
        out["call_d_oi"] / prev_call,
        np.nan,
    )
    out["put_d_oi_pct"] = np.where(
        prev_put.notna() & (prev_put != 0),
        out["put_d_oi"] / prev_put,
        np.nan,
    )

    out = out.sort_values(["Date", "underlying"]).reset_index(drop=True)
    for col in DAILY_SUMMARY_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[DAILY_SUMMARY_COLUMNS]


def _date_in_plan(snap_dt: dt.date, plan: UpdatePlan) -> bool:
    if plan.action == "skip":
        return False
    if plan.fetch_start is not None and snap_dt < plan.fetch_start:
        return False
    if plan.fetch_end is not None and snap_dt > plan.fetch_end:
        return False
    return True


def _resolve_output_paths(
    config: OCCOptionPositioningConfig,
    asset_type: str,
) -> Tuple[str, str, Optional[str], Optional[str]]:
    out_dir = Path(config.output_dir)
    default_daily = str(out_dir / config.daily_filename_template.format(asset_type=asset_type))
    default_exp = str(out_dir / config.expiration_filename_template.format(asset_type=asset_type))

    prev_entry = config.previous_output_paths.get(asset_type, {})
    prev_daily = prev_entry.get("daily") or default_daily
    prev_exp = prev_entry.get("expiration") or default_exp
    return default_daily, default_exp, prev_daily, prev_exp


class OCCOptionPositioningMonitor:
    """Computes and incrementally updates OCC option positioning summaries grouped by asset_type."""

    def __init__(self, config: OCCOptionPositioningConfig):
        self.config = config
        self.source_config = load_occ_source_config(config.occ_source_config_path)
        if config.option_specs:
            specs = tuple(config.option_specs)
        elif config.option_mapping_path:
            specs = load_occ_option_mapping(config.option_mapping_path)
        else:
            raise ValueError(
                "OCCOptionPositioningConfig requires either option_specs or option_mapping_path."
            )
        if config.asset_types:
            allowed_types = {str(t).strip().lower() for t in config.asset_types if str(t).strip()}
            specs = tuple(s for s in specs if s.asset_type in allowed_types)
        if not specs:
            raise ValueError("No OCC option underlyings matched the configured mapping/asset_types.")
        self.specs: Tuple[OCCOptionSpec, ...] = specs

    def _grouped_specs(self) -> Dict[str, List[OCCOptionSpec]]:
        grouped: Dict[str, List[OCCOptionSpec]] = {}
        for spec in self.specs:
            grouped.setdefault(spec.asset_type, []).append(spec)
        return grouped

    def run(self) -> Dict[str, object]:
        grouped = self._grouped_specs()
        plans: Dict[str, Tuple[UpdatePlan, UpdatePlan, str, str, Optional[str], Optional[str]]] = {}
        for asset_type in grouped:
            daily_out, exp_out, prev_daily, prev_exp = _resolve_output_paths(self.config, asset_type)
            daily_plan = plan_output(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                prev_path=prev_daily,
                date_col="Date",
            )
            exp_plan = plan_output(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                prev_path=prev_exp,
                date_col="Date",
            )
            plans[asset_type] = (daily_plan, exp_plan, daily_out, exp_out, prev_daily, prev_exp)

        if all(p[0].action == "skip" and p[1].action == "skip" for p in plans.values()):
            return {
                "status": "skipped",
                "reason": "All asset_type daily and expiration summaries are already up to date.",
                "asset_types": sorted(grouped.keys()),
            }

        puller = OCCDataPull(self.source_config)
        today_et = current_market_date(self.source_config.market_tz)
        cfg_end = parse_iso_date(self.config.end_date, "end_date") or today_et

        # Fetch live today snapshot only when end_date allows today and at least one output needs it.
        need_live_today = cfg_end >= today_et and any(
            _date_in_plan(today_et, p[0]) or _date_in_plan(today_et, p[1])
            for p in plans.values()
        )
        all_underlyings = [s.underlying for s in self.specs]
        if need_live_today:
            puller.load_or_fetch_snapshot(all_underlyings, snapshot_date=today_et, refresh=False)

        available_snapshots = puller.list_available_snapshots()
        needed_dates: List[dt.date] = []
        for snap_dt, _ in available_snapshots:
            if any(
                _date_in_plan(snap_dt, p[0]) or _date_in_plan(snap_dt, p[1])
                for p in plans.values()
            ):
                needed_dates.append(snap_dt)

        new_daily_by_type: Dict[str, List[pd.DataFrame]] = {at: [] for at in grouped}
        new_exp_by_type: Dict[str, List[pd.DataFrame]] = {at: [] for at in grouped}

        for snap_dt in needed_dates:
            snap_df = puller.load_snapshot(snap_dt)
            if snap_df.empty:
                continue
            for asset_type, specs in grouped.items():
                daily_plan, exp_plan = plans[asset_type][0], plans[asset_type][1]
                want_daily = _date_in_plan(snap_dt, daily_plan)
                want_exp = _date_in_plan(snap_dt, exp_plan)
                if not want_daily and not want_exp:
                    continue
                d_df, e_df = compute_snapshot_summaries(snap_df, specs, snapshot_date=snap_dt)
                if want_daily and not d_df.empty:
                    new_daily_by_type[asset_type].append(d_df)
                if want_exp and not e_df.empty:
                    new_exp_by_type[asset_type].append(e_df)

        outputs_summary: Dict[str, Dict[str, Any]] = {}
        for asset_type in grouped:
            daily_plan, exp_plan, daily_out, exp_out, prev_daily, prev_exp = plans[asset_type]
            asset_result: Dict[str, Any] = {}

            # 1. Daily underlying summary
            if daily_plan.action == "skip":
                existing_rows = (
                    len(pd.read_csv(prev_daily))
                    if prev_daily and Path(prev_daily).is_file()
                    else 0
                )
                asset_result["daily"] = {
                    "action": "skip",
                    "path": prev_daily,
                    "rows": existing_rows,
                }
            else:
                new_d = (
                    pd.concat(new_daily_by_type[asset_type], ignore_index=True)
                    if new_daily_by_type[asset_type]
                    else pd.DataFrame(columns=DAILY_SUMMARY_COLUMNS)
                )
                merged_d = merge_and_write_long_csv(
                    new_df=new_d,
                    out_path=daily_out,
                    existing_path=prev_daily,
                    date_col="Date",
                    key_cols=("Date", "underlying"),
                )
                if not merged_d.empty:
                    merged_d = recompute_daily_oi_deltas(merged_d)
                    merged_d.to_csv(daily_out, index=False)
                asset_result["daily"] = {
                    "action": daily_plan.action,
                    "path": daily_out,
                    "new_rows": len(new_d),
                    "total_rows": len(merged_d),
                }

            # 2. Daily underlying × expiration summary
            if exp_plan.action == "skip":
                existing_rows = (
                    len(pd.read_csv(prev_exp))
                    if prev_exp and Path(prev_exp).is_file()
                    else 0
                )
                asset_result["expiration"] = {
                    "action": "skip",
                    "path": prev_exp,
                    "rows": existing_rows,
                }
            else:
                new_e = (
                    pd.concat(new_exp_by_type[asset_type], ignore_index=True)
                    if new_exp_by_type[asset_type]
                    else pd.DataFrame(columns=EXPIRATION_SUMMARY_COLUMNS)
                )
                merged_e = merge_and_write_long_csv(
                    new_df=new_e,
                    out_path=exp_out,
                    existing_path=prev_exp,
                    date_col="Date",
                    key_cols=("Date", "underlying", "expiration_date"),
                )
                asset_result["expiration"] = {
                    "action": exp_plan.action,
                    "path": exp_out,
                    "new_rows": len(new_e),
                    "total_rows": len(merged_e),
                }

            outputs_summary[asset_type] = asset_result

        return {
            "status": "ok",
            "snapshot_dates_processed": [d.isoformat() for d in needed_dates],
            "underlyings": len(self.specs),
            "outputs": outputs_summary,
        }
