from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests


DEFAULT_PPD_SOURCE_CONFIG_PATH = "data_source_tool/ppd_source_config.json"
CANONICAL_PPD_BUCKETS = (
    "equity_domestic",
    "equity_intl",
    "bond_treasury",
    "bond_corporate",
    "bond_core",
    "cash",
    "alternatives",
)


@dataclass
class PPDSourceConfig:
    """Static URLs, caching, column mapping, and raw-persistence config for Public Plans Data pulls."""

    investment_detailed_url: str = ""
    retsys_data_url: str = ""
    raw_output_dir: str = str(Path("inputs") / "data")
    investment_detailed_filename: str = "ppd_investment_detailed.xlsx"
    retsys_data_filename: str = "ppd_retsys_data.xlsx"
    local_full_dataset_filename: str = "ppd-data-latest.csv"
    raw_allocations_filename: str = "ppd_plan_allocations_raw.csv"
    refresh_after_days: int = 30
    http_timeout: int = 45
    http_retries: int = 3
    retry_backoff_sec: float = 1.0
    user_agent: str = "Mozilla/5.0 (compatible; PensionRebalancingMonitor/1.0)"
    asset_class_map: Dict[str, List[str]] = field(default_factory=dict)
    config_path: Optional[str] = field(default=None, repr=False)


def load_ppd_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> PPDSourceConfig:
    """Load PPD source configuration from JSON and apply optional overrides."""
    defaults = PPDSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"PPD source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_PPD_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "ppd_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"PPD config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    raw_map = data.get("asset_class_map")
    if raw_map is not None:
        if not isinstance(raw_map, dict):
            raise ValueError("'asset_class_map' in PPD source config must be a JSON object.")
        data["asset_class_map"] = {
            str(bucket).strip(): [str(item).strip() for item in items if str(item).strip()]
            for bucket, items in raw_map.items()
            if isinstance(items, list)
        }

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = PPDSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


class PPDDataSource:
    """Standalone Public Plans Data (PPD) puller managing raw Excel/CSV caches under inputs/data/."""

    def __init__(self, config: Optional[PPDSourceConfig] = None):
        self.config = config or load_ppd_source_config()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.config.user_agent})

    def _raw_dir(self) -> Path:
        p = Path(self.config.raw_output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def investment_detailed_path(self) -> Path:
        return Path(self.config.raw_output_dir) / self.config.investment_detailed_filename

    @property
    def retsys_data_path(self) -> Path:
        return Path(self.config.raw_output_dir) / self.config.retsys_data_filename

    @property
    def raw_allocations_path(self) -> Path:
        return Path(self.config.raw_output_dir) / self.config.raw_allocations_filename

    def _is_stale(self, path: Path) -> bool:
        if not path.is_file():
            return True
        max_age = max(0, int(self.config.refresh_after_days))
        if max_age == 0:
            return False
        age_days = (time.time() - path.stat().st_mtime) / 86400.0
        return age_days >= max_age

    def _download_file(self, url: str, dest: Path) -> Path:
        if not url:
            raise ValueError(f"Cannot download {dest.name}: URL is empty in PPD source config.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        retries = max(1, int(self.config.http_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = self.session.get(url, timeout=self.config.http_timeout)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
                return dest
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(float(self.config.retry_backoff_sec) * (2.0 ** attempt))
        raise RuntimeError(f"PPD download failed for {url}: {last_exc}") from last_exc

    def ensure_raw_workbooks(self, force_refresh: bool = False) -> Tuple[Path, Optional[Path]]:
        """Download PPD detailed investment and retirement-system Excel workbooks if missing or stale."""
        inv_path = self.investment_detailed_path
        if force_refresh or self._is_stale(inv_path):
            if self.config.investment_detailed_url:
                try:
                    self._download_file(self.config.investment_detailed_url, inv_path)
                except RuntimeError as exc:
                    if not inv_path.is_file():
                        raise
                    print(f"[ppd_data_source] Refresh failed, using cached {inv_path}: {exc}")

        rs_path = self.retsys_data_path
        if force_refresh or self._is_stale(rs_path):
            if self.config.retsys_data_url:
                try:
                    self._download_file(self.config.retsys_data_url, rs_path)
                except RuntimeError as exc:
                    if not rs_path.is_file():
                        print(f"[ppd_data_source] RetSysData unavailable ({exc}); proceeding equal-weighted.")
                        return inv_path, None
                    print(f"[ppd_data_source] Refresh failed, using cached {rs_path}: {exc}")
        return inv_path, rs_path if rs_path.is_file() else None

    def _aggregate_bucket_matrix(
        self,
        df: pd.DataFrame,
        suffix: str,
    ) -> pd.DataFrame:
        """Sum PPD asset-class columns matching each canonical bucket for suffix '_Trgt' or '_Actl'."""
        cols_lower = {str(c).lower(): c for c in df.columns}
        out = pd.DataFrame(index=df.index)
        for bucket in CANONICAL_PPD_BUCKETS:
            prefixes = self.config.asset_class_map.get(bucket, [])
            matched = [
                cols_lower[f"{prefix}{suffix}".lower()]
                for prefix in prefixes
                if f"{prefix}{suffix}".lower() in cols_lower
            ]
            if matched:
                num = df[matched].apply(pd.to_numeric, errors="coerce")
                all_na = num.isna().all(axis=1)
                total = num.sum(axis=1, min_count=1)
                total = total.mask(all_na, np.nan)
                out[f"{bucket}{suffix.lower()}"] = total
            else:
                out[f"{bucket}{suffix.lower()}"] = np.nan
        return out

    def _load_retsys_aum(self, rs_path: Optional[Path]) -> pd.DataFrame:
        """Load per-(fund_id, fy) market assets from RetSysData.xlsx when available."""
        if rs_path is None or not rs_path.is_file():
            return pd.DataFrame(columns=["ppd_id", "fy", "mkt_assets_net"])
        rs = pd.read_excel(rs_path)
        id_col = "fund_id" if "fund_id" in rs.columns else ("ppd_id" if "ppd_id" in rs.columns else None)
        asset_col = "MktAssets_net" if "MktAssets_net" in rs.columns else None
        if id_col is None or asset_col is None or "fy" not in rs.columns:
            return pd.DataFrame(columns=["ppd_id", "fy", "mkt_assets_net"])
        out = pd.DataFrame(
            {
                "ppd_id": pd.to_numeric(rs[id_col], errors="coerce"),
                "fy": pd.to_numeric(rs["fy"], errors="coerce"),
                "mkt_assets_net": pd.to_numeric(rs[asset_col], errors="coerce"),
            }
        ).dropna(subset=["ppd_id", "fy"])
        out["ppd_id"] = out["ppd_id"].astype(int)
        out["fy"] = out["fy"].astype(int)
        out = out.groupby(["ppd_id", "fy"], as_index=False)["mkt_assets_net"].sum(min_count=1)
        return out

    def build_plan_allocations(
        self,
        inv_path: Optional[Path] = None,
        rs_path: Optional[Path] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Parse PPD workbooks into normalized per-(ppd_id, fy) actual/target weights and cache CSV."""
        if inv_path is None:
            inv_path, auto_rs = self.ensure_raw_workbooks(force_refresh=force_refresh)
            if rs_path is None:
                rs_path = auto_rs
        if not inv_path.is_file():
            raise FileNotFoundError(f"PPD detailed investment workbook not found: {inv_path}")

        inv = pd.read_excel(inv_path)
        if "ppd_id" not in inv.columns or "fy" not in inv.columns:
            raise ValueError(f"PPD workbook {inv_path} missing required columns 'ppd_id' and 'fy'.")

        meta = pd.DataFrame(
            {
                "ppd_id": pd.to_numeric(inv["ppd_id"], errors="coerce"),
                "fy": pd.to_numeric(inv["fy"], errors="coerce"),
                "plan_name": inv["PlanName"].astype(str) if "PlanName" in inv.columns else "",
            },
            index=inv.index,
        )
        trgt = self._aggregate_bucket_matrix(inv, "_Trgt")
        actl = self._aggregate_bucket_matrix(inv, "_Actl")
        merged = pd.concat([meta, trgt, actl], axis=1).dropna(subset=["ppd_id", "fy"])
        merged["ppd_id"] = merged["ppd_id"].astype(int)
        merged["fy"] = merged["fy"].astype(int)

        # Deduplicate any multi-tier rows per plan-year by taking mean share where reported.
        weight_cols = [c for c in merged.columns if c.endswith(("_trgt", "_actl"))]
        merged = (
            merged.groupby(["ppd_id", "fy"], as_index=False)
            .agg({"plan_name": "first", **{c: "mean" for c in weight_cols}})
        )

        # Normalize percentage-point entries (0..100) if any workbook uses 0..100 scale.
        for c in weight_cols:
            vals = pd.to_numeric(merged[c], errors="coerce")
            if vals.dropna().quantile(0.95) > 2.0:
                merged[c] = vals / 100.0

        # Join plan/system market assets for AUM weighting; forward-fill latest known AUM per plan.
        aum_df = self._load_retsys_aum(rs_path)
        if not aum_df.empty:
            merged = merged.merge(aum_df, on=["ppd_id", "fy"], how="left")
            merged = merged.sort_values(["ppd_id", "fy"])
            merged["mkt_assets_net"] = merged.groupby("ppd_id")["mkt_assets_net"].ffill()
        else:
            merged["mkt_assets_net"] = np.nan

        # Compute total reported target/actual sums so downstream filtering can drop sparse rows.
        trgt_cols = [f"{b}_trgt" for b in CANONICAL_PPD_BUCKETS]
        actl_cols = [f"{b}_actl" for b in CANONICAL_PPD_BUCKETS]
        merged["total_reported_trgt"] = merged[trgt_cols].sum(axis=1, min_count=1)
        merged["total_reported_actl"] = merged[actl_cols].sum(axis=1, min_count=1)

        out_path = self.raw_allocations_path
        if out_path.is_file() and not force_refresh:
            existing = pd.read_csv(out_path)
            if {"ppd_id", "fy"}.issubset(existing.columns):
                combined = pd.concat([existing, merged], ignore_index=True)
                combined["ppd_id"] = pd.to_numeric(combined["ppd_id"], errors="coerce")
                combined["fy"] = pd.to_numeric(combined["fy"], errors="coerce")
                combined = combined.dropna(subset=["ppd_id", "fy"])
                combined["ppd_id"] = combined["ppd_id"].astype(int)
                combined["fy"] = combined["fy"].astype(int)
                merged = combined.drop_duplicates(subset=["ppd_id", "fy"], keep="last")

        merged = merged.sort_values(["fy", "ppd_id"]).reset_index(drop=True)
        self._raw_dir()
        merged.to_csv(out_path, index=False)
        return merged

    def load_or_fetch_allocations(self, force_refresh: bool = False) -> pd.DataFrame:
        """Load cached ppd_plan_allocations_raw.csv, rebuilding from workbooks/network if missing or stale."""
        out_path = self.raw_allocations_path
        if not force_refresh and out_path.is_file() and not self._is_stale(out_path):
            df = pd.read_csv(out_path)
            if not df.empty:
                return df
        return self.build_plan_allocations(force_refresh=force_refresh)

    def summarize_yearly_weights(
        self,
        plan_df: Optional[pd.DataFrame] = None,
        suffix: str = "_trgt",
        min_reported_sum: float = 0.5,
        max_reported_sum: float = 1.25,
    ) -> pd.DataFrame:
        """Aggregate per-plan PPD weights to AUM-weighted (fallback equal-weighted) annual allocation table."""
        df = plan_df.copy() if plan_df is not None else self.load_or_fetch_allocations()
        if df.empty:
            return pd.DataFrame()

        sum_col = "total_reported_trgt" if suffix == "_trgt" else "total_reported_actl"
        cols = [f"{b}{suffix}" for b in CANONICAL_PPD_BUCKETS if f"{b}{suffix}" in df.columns]
        if not cols or sum_col not in df.columns:
            return pd.DataFrame()

        valid = df.copy()
        valid[sum_col] = pd.to_numeric(valid[sum_col], errors="coerce")
        valid = valid[(valid[sum_col] >= min_reported_sum) & (valid[sum_col] <= max_reported_sum)]
        if valid.empty:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        for fy, grp in valid.groupby("fy", sort=True):
            aum = pd.to_numeric(grp.get("mkt_assets_net", pd.Series(np.nan, index=grp.index)), errors="coerce")
            aum = aum.where(aum > 0.0, np.nan)
            use_aum = aum.notna().sum() >= max(1, int(0.3 * len(grp)))
            if use_aum:
                weights = aum.fillna(0.0).to_numpy(dtype=float)
                weight_method = "aum_weighted"
            else:
                weights = np.ones(len(grp), dtype=float)
                weight_method = "equal_weighted"

            rec: Dict[str, Any] = {
                "fy": int(fy),
                "plan_count": int(len(grp)),
                "weight_method": weight_method,
            }
            total_w = 0.0
            for b in CANONICAL_PPD_BUCKETS:
                col = f"{b}{suffix}"
                if col not in grp.columns:
                    rec[b] = 0.0
                    continue
                vals = pd.to_numeric(grp[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                denom = float(weights.sum())
                val = float(np.dot(vals, weights) / denom) if denom > 0.0 else 0.0
                val = max(0.0, val)
                rec[b] = val
                total_w += val

            if total_w > 0.0:
                for b in CANONICAL_PPD_BUCKETS:
                    rec[b] = rec[b] / total_w
            rows.append(rec)

        return pd.DataFrame(rows).sort_values("fy").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and normalize Public Plans Data (PPD) pension asset allocations into inputs/data/."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_PPD_SOURCE_CONFIG_PATH,
        help=f"Path to PPD source config JSON (default: {DEFAULT_PPD_SOURCE_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download of raw PPD Excel workbooks even if cached files are fresh.",
    )
    args = parser.parse_args()
    cfg = load_ppd_source_config(args.config)
    src = PPDDataSource(cfg)
    plan_df = src.build_plan_allocations(force_refresh=args.refresh)
    yearly = src.summarize_yearly_weights(plan_df, suffix="_trgt")
    print(
        f"[ppd_data_source] Saved {len(plan_df)} plan-year rows -> {src.raw_allocations_path} "
        f"(years: {int(plan_df['fy'].min())}-{int(plan_df['fy'].max())})"
    )
    if not yearly.empty:
        print("[ppd_data_source] Latest AUM-weighted target weights:")
        print(yearly.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
