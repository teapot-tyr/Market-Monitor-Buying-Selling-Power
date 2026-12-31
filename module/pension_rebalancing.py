from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from data_source_tool.fed_data_source import FedDataSource, load_fed_source_config
from util.math_tools import implied_revaluation, rolling_zscore, safe_ratio
from data_source_tool.ppd_data_source import PPDDataSource, load_ppd_source_config
from data_source_tool.sec_pension_data_source import SECPensionDataSource, load_sec_pension_source_config
from util.updating_utils import (
    compute_fetch_window,
    effective_end_date,
    plan_output,
    save_or_load_date_csv,
)
from data_source_tool.yfinance_data_source import YFinanceDataSource, load_yfinance_source_config


DEFAULT_PENSION_MAPPING_PATH = "data_source_tool/pension_rebalancing_mapping.json"

ASSET_CLASSES: Tuple[str, ...] = (
    "equity_domestic",
    "equity_intl",
    "bond_treasury",
    "bond_corporate",
    "bond_core",
    "cash",
    "alternatives",
)
LIQUID_ASSET_CLASSES: Tuple[str, ...] = (
    "equity_domestic",
    "equity_intl",
    "bond_treasury",
    "bond_corporate",
    "bond_core",
    "cash",
)
EQUITY_ASSET_CLASSES: Tuple[str, ...] = ("equity_domestic", "equity_intl")
BOND_ASSET_CLASSES: Tuple[str, ...] = ("bond_treasury", "bond_corporate", "bond_core")
PENSION_BUCKETS: Tuple[str, ...] = (
    "state_local_db",
    "private_db",
    "private_dc",
    "state_local_dc",
    "federal_db",
    "federal_dc",
)
DB_BUCKETS: Tuple[str, ...] = ("state_local_db", "private_db", "federal_db")
BENCHMARK_PROXY_ALIASES: Dict[str, str] = {"SPX": "^GSPC"}


@dataclass
class PensionRebalancingConfig:
    """Runtime configuration for the PensionRebalancingMonitor sub-module."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_paths: Dict[str, str] = field(default_factory=dict)
    output_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "quarterly_holdings": str(Path("outputs") / "pension_z1_holdings_quarterly.csv"),
            "rebalancing_pressure": str(Path("outputs") / "pension_rebalancing_pressure.csv"),
        }
    )
    warmup_days: int = 400
    fed_config_path: Optional[str] = "data_source_tool/fed_source_config.json"
    ppd_config_path: Optional[str] = "data_source_tool/ppd_source_config.json"
    sec_pension_config_path: Optional[str] = "data_source_tool/sec_pension_source_config.json"
    yfinance_config_path: Optional[str] = "data_source_tool/yfinance_source_config.json"
    mapping_path: Optional[str] = DEFAULT_PENSION_MAPPING_PATH
    benchmark_proxies: Optional[Dict[str, Optional[str]]] = None
    target_weights_override: Optional[Dict[str, Optional[Dict[str, float]]]] = None
    rebalance_participation: Optional[Dict[str, float]] = None
    drift_band_bps: Optional[float] = None
    use_ppd_targets: Optional[bool] = None
    use_sec_targets: Optional[bool] = None
    z_window_daily: Optional[int] = None
    z_clip: Optional[float] = None
    z_min_periods_divisor: Optional[int] = None
    z_min_periods_floor: Optional[int] = None
    month_end_window_days: Optional[int] = None
    quarter_end_window_days: Optional[int] = None


def load_pension_mapping(mapping_path: Union[str, Path]) -> Dict[str, Any]:
    """Load externalized pension rebalancing mapping JSON."""
    p = Path(mapping_path)
    if not p.is_file() and not p.is_absolute():
        alt = Path("data_source_tool") / p
        if alt.is_file():
            p = alt
    if not p.is_file():
        raise FileNotFoundError(f"Pension rebalancing mapping not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Pension mapping {p} must be a JSON object.")
    return payload


def _normalize_weights(raw: Dict[str, Any]) -> Dict[str, float]:
    out = {a: max(0.0, float(raw.get(a, 0.0) or 0.0)) for a in ASSET_CLASSES}
    total = sum(out.values())
    if total <= 0.0:
        raise ValueError(f"Target weight dictionary sums to zero: {raw!r}")
    return {a: v / total for a, v in out.items()}


def _resolve_proxy_ticker(symbol: Optional[str]) -> Optional[str]:
    if symbol is None:
        return None
    s = str(symbol).strip()
    if not s:
        return None
    return BENCHMARK_PROXY_ALIASES.get(s.upper(), s)


def _lookup_yearly_weight_row(yearly_df: pd.DataFrame, target_year: int) -> Optional[Dict[str, float]]:
    if yearly_df is None or yearly_df.empty or "fy" not in yearly_df.columns:
        return None
    eligible = yearly_df[pd.to_numeric(yearly_df["fy"], errors="coerce") <= target_year]
    row = eligible.sort_values("fy").iloc[-1] if not eligible.empty else yearly_df.sort_values("fy").iloc[0]
    raw = {a: float(pd.to_numeric(row.get(a, 0.0), errors="coerce") or 0.0) for a in ASSET_CLASSES}
    if sum(raw.values()) <= 0.0:
        return None
    return _normalize_weights(raw)


def _compute_period_end_distances(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Return number of trading days remaining until the end of each calendar month ('M') or quarter ('Q')."""
    if index.empty:
        return pd.Series(dtype=float, index=index)
    periods = index.to_period(freq)
    out = np.zeros(len(index), dtype=float)
    pos = 0
    while pos < len(index):
        p = periods[pos]
        end = pos
        while end + 1 < len(index) and periods[end + 1] == p:
            end += 1
        length = end - pos + 1
        out[pos : end + 1] = np.arange(length - 1, -1, -1, dtype=float)
        pos = end + 1
    return pd.Series(out, index=index)


class PensionRebalancingMonitor:
    """Estimates U.S. pension equity/bond rebalancing pressure using Fed Z.1, PPD, SEC EDGAR, and total-return proxies."""

    Z1_ALIASES = frozenset(
        {
            "z1_priv_db_funded_assets",
            "z1_priv_db_fin_assets",
            "z1_priv_db_sponsor_claims",
            "z1_priv_db_entitlements",
            "z1_priv_db_equities",
            "z1_priv_db_equities_tx",
            "z1_priv_db_mutual_funds",
            "z1_priv_db_mutual_funds_tx",
            "z1_priv_db_treasuries",
            "z1_priv_db_treasuries_tx",
            "z1_priv_db_corp_bonds",
            "z1_priv_db_corp_bonds_tx",
            "z1_priv_db_debt_securities",
            "z1_priv_dc_fin_assets",
            "z1_priv_dc_equities",
            "z1_priv_dc_equities_tx",
            "z1_priv_dc_equities_all",
            "z1_priv_dc_equities_ind_tx",
            "z1_priv_dc_mutual_funds",
            "z1_priv_dc_mutual_funds_tx",
            "z1_priv_dc_treasuries",
            "z1_priv_dc_corp_bonds",
            "z1_priv_dc_debt_securities",
            "z1_sl_db_funded_assets",
            "z1_sl_db_fin_assets",
            "z1_sl_db_sponsor_claims",
            "z1_sl_db_entitlements",
            "z1_sl_db_equities",
            "z1_sl_db_equities_tx",
            "z1_sl_db_equities_ind",
            "z1_sl_db_equities_ind_tx",
            "z1_sl_db_mutual_funds",
            "z1_sl_db_treasuries",
            "z1_sl_db_treasuries_tx",
            "z1_sl_db_corp_bonds",
            "z1_sl_db_corp_bonds_tx",
            "z1_sl_db_debt_securities",
            "z1_sl_dc_fin_assets",
            "z1_sl_dc_mutual_funds",
            "z1_fed_db_funded_assets",
            "z1_fed_db_fin_assets",
            "z1_fed_db_fin_assets_tx",
            "z1_fed_db_sponsor_claims",
            "z1_fed_dc_fin_assets",
            "z1_fed_equities",
            "z1_fed_tsp_equities",
            "z1_fed_treasuries",
            "z1_fed_corp_bonds",
            "z1_fed_debt_securities",
            "z1_fed_tsp_g_fund_tx",
        }
    )

    def __init__(self, config: PensionRebalancingConfig):
        self.config = config
        self.mapping = load_pension_mapping(config.mapping_path or DEFAULT_PENSION_MAPPING_PATH)
        self.last_quarterly_df: pd.DataFrame = pd.DataFrame()
        self.last_daily_df: pd.DataFrame = pd.DataFrame()

    def _effective_proxies(self) -> Dict[str, Optional[str]]:
        base = dict(self.mapping.get("benchmark_proxies", {}))
        if self.config.benchmark_proxies:
            for k, v in self.config.benchmark_proxies.items():
                base[str(k)] = v
        return {a: _resolve_proxy_ticker(base.get(a)) for a in LIQUID_ASSET_CLASSES}

    def _effective_participation(self) -> Dict[str, float]:
        base = {str(k): float(v) for k, v in self.mapping.get("rebalance_participation", {}).items()}
        if self.config.rebalance_participation:
            for k, v in self.config.rebalance_participation.items():
                base[str(k)] = float(v)
        return {b: max(0.0, base.get(b, 0.0)) for b in PENSION_BUCKETS}

    def _effective_param(self, name: str, default: Any) -> Any:
        cfg_val = getattr(self.config, name, None)
        if cfg_val is not None:
            return cfg_val
        return self.mapping.get(name, default)

    def _fetch_z1_quarterly(self, start_date: str, end_date: str) -> pd.DataFrame:
        fed_path = (
            self.config.fed_config_path
            if (self.config.fed_config_path and Path(self.config.fed_config_path).is_file())
            else None
        )
        fed_src = FedDataSource(load_fed_source_config(fed_path))
        series_map = {k: v for k, v in fed_src.config.fred_series.items() if k in self.Z1_ALIASES}
        if not series_map:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
        raw = fed_src.fetch_fred_series_raw(start_date=start_date, end_date=end_date, series_map=series_map)
        if raw is None or raw.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
        return raw.sort_index()

    def _load_ppd_yearly_targets(self) -> pd.DataFrame:
        if not bool(self._effective_param("use_ppd_targets", True)):
            return pd.DataFrame()
        if not self.config.ppd_config_path or not Path(self.config.ppd_config_path).is_file():
            return pd.DataFrame()
        try:
            src = PPDDataSource(load_ppd_source_config(self.config.ppd_config_path))
            plan_df = src.load_or_fetch_allocations()
            return src.summarize_yearly_weights(
                plan_df,
                suffix="_trgt",
                min_reported_sum=float(self.mapping.get("ppd_min_reported_sum", 0.5)),
                max_reported_sum=float(self.mapping.get("ppd_max_reported_sum", 1.25)),
            )
        except Exception as exc:
            print(f"[pension_rebalancing] PPD targets unavailable ({exc}); falling back to mapping defaults.")
            return pd.DataFrame()

    def _load_sec_yearly_targets(self) -> pd.DataFrame:
        if not bool(self._effective_param("use_sec_targets", True)):
            return pd.DataFrame()
        if not self.config.sec_pension_config_path or not Path(self.config.sec_pension_config_path).is_file():
            return pd.DataFrame()
        try:
            src = SECPensionDataSource(load_sec_pension_source_config(self.config.sec_pension_config_path))
            sponsor_df = src.load_or_fetch_allocations()
            return src.summarize_yearly_weights(
                sponsor_df,
                suffix="_trgt",
                min_reported_sum=float(self.mapping.get("sec_min_reported_sum", 0.5)),
                max_reported_sum=float(self.mapping.get("sec_max_reported_sum", 1.25)),
            )
        except Exception as exc:
            print(f"[pension_rebalancing] SEC targets unavailable ({exc}); falling back to mapping defaults.")
            return pd.DataFrame()

    def _resolve_bucket_targets(
        self,
        bucket: str,
        year: int,
        ppd_yearly: pd.DataFrame,
        sec_yearly: pd.DataFrame,
    ) -> Tuple[Dict[str, float], str]:
        overrides = self.config.target_weights_override or {}
        ov = overrides.get(bucket)
        if isinstance(ov, dict) and ov:
            return _normalize_weights(ov), "override"

        if bucket == "state_local_db" and not ppd_yearly.empty:
            row_w = _lookup_yearly_weight_row(ppd_yearly, year)
            if row_w is not None:
                return row_w, "ppd"

        if bucket == "private_db" and not sec_yearly.empty:
            row_w = _lookup_yearly_weight_row(sec_yearly, year)
            if row_w is not None:
                return row_w, "sec"

        defaults = self.mapping.get("default_target_weights", {})
        if bucket not in defaults:
            raise ValueError(f"Missing target weights for bucket {bucket!r} in {self.config.mapping_path}.")
        return _normalize_weights(defaults[bucket]), "mapping_default"

    def _fetch_proxy_prices(self, start_date: str, end_date: str) -> pd.DataFrame:
        proxies = self._effective_proxies()
        tickers = list(dict.fromkeys(t for t in proxies.values() if t))
        if not tickers:
            return pd.DataFrame()
        yf_path = (
            self.config.yfinance_config_path
            if (self.config.yfinance_config_path and Path(self.config.yfinance_config_path).is_file())
            else None
        )
        yf_src = YFinanceDataSource(load_yfinance_source_config(yf_path))
        payload = yf_src.download_price_and_volume(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            auto_adjust=True,  # Total return (dividend & coupon reinvested).
            include_shares=False,
        )
        close_df = payload.get("close", pd.DataFrame())
        if close_df is None or close_df.empty:
            return pd.DataFrame()
        close_df = close_df.copy()
        close_df.index = pd.to_datetime(close_df.index)
        return close_df.sort_index()

    def build_quarterly_holdings(
        self,
        z1_raw: pd.DataFrame,
        ppd_yearly: pd.DataFrame,
        sec_yearly: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build quarterly Z.1 funded AUM, liabilities, funded ratios, look-through holdings & target metadata."""
        if z1_raw.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))

        scale = 1.0 / 1000.0  # FRED Z.1 units are Millions of USD -> convert to Billions of USD.
        mf_lt = self.mapping.get("mf_lookthrough_shares", {})
        mf_eq = float(mf_lt.get("equity_domestic", 0.45)) + float(mf_lt.get("equity_intl", 0.20))
        mf_bond = float(mf_lt.get("bond_core", 0.28))
        mf_cash = float(mf_lt.get("cash", 0.07))

        def _col(name: str) -> pd.Series:
            if name in z1_raw.columns:
                return pd.to_numeric(z1_raw[name], errors="coerce") * scale
            return pd.Series(np.nan, index=z1_raw.index)

        out = pd.DataFrame(index=z1_raw.index)
        out.index.name = "Date"

        # Investable AUM (Total Funded Assets for DB plans; Total Financial Assets for DC plans).
        out["private_db_aum_usd_b"] = _col("z1_priv_db_funded_assets")
        out["private_db_fin_assets_usd_b"] = _col("z1_priv_db_fin_assets")
        out["private_db_sponsor_claims_usd_b"] = _col("z1_priv_db_sponsor_claims")
        out["private_db_entitlements_usd_b"] = _col("z1_priv_db_entitlements")
        out["private_db_funded_ratio"] = safe_ratio(
            out["private_db_aum_usd_b"], out["private_db_entitlements_usd_b"]
        )

        out["state_local_db_aum_usd_b"] = _col("z1_sl_db_funded_assets")
        out["state_local_db_fin_assets_usd_b"] = _col("z1_sl_db_fin_assets")
        out["state_local_db_sponsor_claims_usd_b"] = _col("z1_sl_db_sponsor_claims")
        out["state_local_db_entitlements_usd_b"] = _col("z1_sl_db_entitlements")
        out["state_local_db_funded_ratio"] = safe_ratio(
            out["state_local_db_aum_usd_b"], out["state_local_db_entitlements_usd_b"]
        )

        out["private_dc_aum_usd_b"] = _col("z1_priv_dc_fin_assets")
        out["state_local_dc_aum_usd_b"] = _col("z1_sl_dc_fin_assets")
        out["federal_db_aum_usd_b"] = _col("z1_fed_db_funded_assets")
        out["federal_db_sponsor_claims_usd_b"] = _col("z1_fed_db_sponsor_claims")
        out["federal_dc_aum_usd_b"] = _col("z1_fed_dc_fin_assets")

        # Direct + mutual-fund look-through actual holdings ($B).
        pdb_mf = _col("z1_priv_db_mutual_funds").fillna(0.0)
        out["private_db_eq_total_usd_b"] = _col("z1_priv_db_equities") + pdb_mf * mf_eq
        out["private_db_bond_treasury_usd_b"] = _col("z1_priv_db_treasuries")
        out["private_db_bond_corporate_usd_b"] = _col("z1_priv_db_corp_bonds")
        out["private_db_bond_core_usd_b"] = (
            (_col("z1_priv_db_debt_securities") - _col("z1_priv_db_treasuries").fillna(0.0) - _col("z1_priv_db_corp_bonds").fillna(0.0)).clip(lower=0.0)
            + pdb_mf * mf_bond
        )
        out["private_db_cash_est_usd_b"] = pdb_mf * mf_cash
        out["private_db_eq_share"] = safe_ratio(out["private_db_eq_total_usd_b"], out["private_db_aum_usd_b"])

        sldb_mf = _col("z1_sl_db_mutual_funds").fillna(0.0)
        sldb_eq_ind = _col("z1_sl_db_equities_ind")
        out["state_local_db_eq_total_usd_b"] = _col("z1_sl_db_equities") + sldb_eq_ind.fillna(sldb_mf * mf_eq)
        out["state_local_db_bond_treasury_usd_b"] = _col("z1_sl_db_treasuries")
        out["state_local_db_bond_corporate_usd_b"] = _col("z1_sl_db_corp_bonds")
        out["state_local_db_bond_core_usd_b"] = (
            (_col("z1_sl_db_debt_securities") - _col("z1_sl_db_treasuries").fillna(0.0) - _col("z1_sl_db_corp_bonds").fillna(0.0)).clip(lower=0.0)
            + sldb_mf * mf_bond
        )
        out["state_local_db_cash_est_usd_b"] = sldb_mf * mf_cash
        out["state_local_db_eq_share"] = safe_ratio(
            out["state_local_db_eq_total_usd_b"], out["state_local_db_aum_usd_b"]
        )

        pdc_mf = _col("z1_priv_dc_mutual_funds").fillna(0.0)
        out["private_dc_eq_total_usd_b"] = _col("z1_priv_dc_equities_all").fillna(
            _col("z1_priv_dc_equities") + pdc_mf * mf_eq
        )
        out["private_dc_bond_total_usd_b"] = _col("z1_priv_dc_debt_securities").fillna(0.0) + pdc_mf * mf_bond
        out["private_dc_eq_share"] = safe_ratio(out["private_dc_eq_total_usd_b"], out["private_dc_aum_usd_b"])

        # Implied revaluation vs. transactions for direct holdings.
        for label, lvl_key, tx_key in (
            ("private_db_eq", "z1_priv_db_equities", "z1_priv_db_equities_tx"),
            ("private_db_corp_bond", "z1_priv_db_corp_bonds", "z1_priv_db_corp_bonds_tx"),
            ("state_local_db_eq", "z1_sl_db_equities", "z1_sl_db_equities_tx"),
            ("state_local_db_corp_bond", "z1_sl_db_corp_bonds", "z1_sl_db_corp_bonds_tx"),
        ):
            if lvl_key in z1_raw.columns and tx_key in z1_raw.columns:
                out[f"{label}_reval_implied_usd_b"] = implied_revaluation(_col(lvl_key), _col(tx_key))
                out[f"{label}_tx_usd_b"] = _col(tx_key)

        out["total_db_aum_usd_b"] = (
            out["private_db_aum_usd_b"].fillna(0.0)
            + out["state_local_db_aum_usd_b"].fillna(0.0)
            + out["federal_db_aum_usd_b"].fillna(0.0)
        )
        out["total_dc_aum_usd_b"] = (
            out["private_dc_aum_usd_b"].fillna(0.0)
            + out["state_local_dc_aum_usd_b"].fillna(0.0)
            + out["federal_dc_aum_usd_b"].fillna(0.0)
        )
        out["total_pension_aum_usd_b"] = out["total_db_aum_usd_b"] + out["total_dc_aum_usd_b"]

        # Attach resolved target weights & provenance per quarter-year for auditability.
        for bucket in ("state_local_db", "private_db"):
            eq_tgt: List[float] = []
            bond_tgt: List[float] = []
            alt_tgt: List[float] = []
            src_list: List[str] = []
            for dt_idx in out.index:
                w, src = self._resolve_bucket_targets(bucket, int(dt_idx.year), ppd_yearly, sec_yearly)
                eq_tgt.append(sum(w[a] for a in EQUITY_ASSET_CLASSES))
                bond_tgt.append(sum(w[a] for a in BOND_ASSET_CLASSES))
                alt_tgt.append(w["alternatives"])
                src_list.append(src)
            out[f"{bucket}_target_eq_w"] = eq_tgt
            out[f"{bucket}_target_bond_w"] = bond_tgt
            out[f"{bucket}_target_alt_w"] = alt_tgt
            out[f"{bucket}_target_source"] = src_list

        return out

    def _compute_window_rebalance(
        self,
        dates: pd.DatetimeIndex,
        cum_returns: Dict[str, np.ndarray],
        aum_by_bucket: Dict[str, np.ndarray],
        targets_by_bucket: Dict[str, List[Dict[str, float]]],
        participation: Dict[str, float],
        drift_band: float,
    ) -> Dict[str, np.ndarray]:
        """Compute self-funding liquid rebalancing dollar flows ($B) across all buckets for one window."""
        n = len(dates)
        db_flows = {a: np.zeros(n, dtype=float) for a in LIQUID_ASSET_CLASSES}
        tot_flows = {a: np.zeros(n, dtype=float) for a in LIQUID_ASSET_CLASSES}
        bucket_eq_flows = {b: np.zeros(n, dtype=float) for b in PENSION_BUCKETS}
        bucket_eq_drift = {b: np.zeros(n, dtype=float) for b in PENSION_BUCKETS}
        bucket_eq_target = {b: np.zeros(n, dtype=float) for b in PENSION_BUCKETS}

        for b in PENSION_BUCKETS:
            p_b = float(participation.get(b, 0.0))
            aum_arr = aum_by_bucket[b]
            w_list = targets_by_bucket[b]
            for i in range(n):
                a0 = float(aum_arr[i])
                if not np.isfinite(a0) or a0 <= 0.0:
                    continue
                w_tgt = w_list[i]
                liq_tgt_sum = sum(w_tgt[a] for a in LIQUID_ASSET_CLASSES)
                if liq_tgt_sum <= 0.0:
                    continue

                v_all: Dict[str, float] = {}
                for a in ASSET_CLASSES:
                    ret = 0.0 if a == "alternatives" else float(cum_returns[a][i])
                    v_all[a] = a0 * w_tgt[a] * (1.0 + ret)

                v_tot = sum(v_all.values())
                v_liq = sum(v_all[a] for a in LIQUID_ASSET_CLASSES)
                if v_tot <= 0.0 or v_liq <= 0.0:
                    continue

                eq_tgt_w = sum(w_tgt[a] for a in EQUITY_ASSET_CLASSES)
                eq_drift_w = sum(v_all[a] for a in EQUITY_ASSET_CLASSES) / v_tot
                bucket_eq_target[b][i] = eq_tgt_w
                bucket_eq_drift[b][i] = eq_drift_w - eq_tgt_w

                if drift_band > 0.0 and abs(eq_drift_w - eq_tgt_w) < drift_band:
                    continue

                for a in LIQUID_ASSET_CLASSES:
                    w_liq_tilde = w_tgt[a] / liq_tgt_sum
                    trade = p_b * (v_liq * w_liq_tilde - v_all[a])
                    tot_flows[a][i] += trade
                    if b in DB_BUCKETS:
                        db_flows[a][i] += trade
                    if a in EQUITY_ASSET_CLASSES:
                        bucket_eq_flows[b][i] += trade

        return {
            "db_flows": db_flows,
            "tot_flows": tot_flows,
            "bucket_eq_flows": bucket_eq_flows,
            "bucket_eq_drift": bucket_eq_drift,
            "bucket_eq_target": bucket_eq_target,
        }

    def build_rebalancing_pressure(
        self,
        quarterly_df: pd.DataFrame,
        close_df: pd.DataFrame,
        ppd_yearly: pd.DataFrame,
        sec_yearly: pd.DataFrame,
    ) -> pd.DataFrame:
        """Mark latest Z.1 AUM forward using total-return benchmark proxies for MTD, QTD, and YTD windows."""
        if quarterly_df.empty or close_df.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))

        dates = close_df.index.sort_values()
        proxies = self._effective_proxies()
        participation = self._effective_participation()
        drift_band = max(0.0, float(self._effective_param("drift_band_bps", 0.0))) / 10000.0
        me_win = max(1, int(self._effective_param("month_end_window_days", 5)))
        qe_win = max(1, int(self._effective_param("quarter_end_window_days", 5)))
        z_win = max(4, int(self._effective_param("z_window_daily", 60)))
        z_clip = float(self._effective_param("z_clip", 3.0))
        z_div = max(1, int(self._effective_param("z_min_periods_divisor", 3)))
        z_floor = max(2, int(self._effective_param("z_min_periods_floor", 4)))

        # Forward-fill quarterly Z.1 AUM onto daily trading index (bfill leading edge if needed within warmup).
        aum_by_bucket: Dict[str, np.ndarray] = {}
        for b in PENSION_BUCKETS:
            col = f"{b}_aum_usd_b"
            if col in quarterly_df.columns:
                s = quarterly_df[col].reindex(quarterly_df.index.union(dates)).sort_index().ffill().bfill()
                aum_by_bucket[b] = pd.to_numeric(s.reindex(dates), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            else:
                aum_by_bucket[b] = np.zeros(len(dates), dtype=float)

        # Resolve target weights & source tag per bucket per trading day.
        year_cache: Dict[Tuple[str, int], Tuple[Dict[str, float], str]] = {}
        targets_by_bucket: Dict[str, List[Dict[str, float]]] = {}
        source_by_bucket: Dict[str, List[str]] = {}
        for b in PENSION_BUCKETS:
            w_list: List[Dict[str, float]] = []
            s_list: List[str] = []
            for d in dates:
                yr = int(d.year)
                key = (b, yr)
                if key not in year_cache:
                    year_cache[key] = self._resolve_bucket_targets(b, yr, ppd_yearly, sec_yearly)
                w, src = year_cache[key]
                w_list.append(w)
                s_list.append(src)
            targets_by_bucket[b] = w_list
            source_by_bucket[b] = s_list

        # Build aligned total-return price series per liquid asset class.
        px_map: Dict[str, pd.Series] = {}
        for a in LIQUID_ASSET_CLASSES:
            ticker = proxies.get(a)
            if ticker and ticker in close_df.columns:
                px_map[a] = pd.to_numeric(close_df[ticker], errors="coerce").ffill().bfill()
            else:
                px_map[a] = pd.Series(1.0, index=dates, dtype=float)

        def _period_cum_returns(period_freq: str) -> Dict[str, np.ndarray]:
            periods = dates.to_period(period_freq)
            # Use prior period's last trading day as base price so day 1 of a new month/quarter includes its return.
            rets: Dict[str, np.ndarray] = {}
            change_pos = np.flatnonzero(np.r_[True, periods[1:] != periods[:-1]])
            base_idx = np.zeros(len(dates), dtype=int)
            for k, start_i in enumerate(change_pos):
                end_i = change_pos[k + 1] if k + 1 < len(change_pos) else len(dates)
                anchor = max(0, start_i - 1)
                base_idx[start_i:end_i] = anchor
            for a in LIQUID_ASSET_CLASSES:
                vals = px_map[a].to_numpy(dtype=float)
                base_vals = vals[base_idx]
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where((base_vals > 0.0) & np.isfinite(vals) & np.isfinite(base_vals), vals / base_vals - 1.0, 0.0)
                rets[a] = r
            return rets

        d_me = _compute_period_end_distances(dates, "M")
        d_qe = _compute_period_end_distances(dates, "Q")

        cols: Dict[str, Any] = {
            "days_to_month_end": d_me.to_numpy(dtype=int),
            "days_to_quarter_end": d_qe.to_numpy(dtype=int),
            "is_month_end_window": (d_me < me_win).astype(int).to_numpy(),
            "is_quarter_end_window": (d_qe < qe_win).astype(int).to_numpy(),
        }

        for b in PENSION_BUCKETS:
            cols[f"{b}_aum_usd_b"] = aum_by_bucket[b]
            cols[f"{b}_target_source"] = source_by_bucket[b]

        for win_label, freq in (("mtd", "M"), ("qtd", "Q"), ("ytd", "Y")):
            cum_r = _period_cum_returns(freq)
            if win_label in ("mtd", "qtd"):
                for a in LIQUID_ASSET_CLASSES:
                    cols[f"ret_{win_label}_{a}"] = cum_r[a]
            res = self._compute_window_rebalance(
                dates=dates,
                cum_returns=cum_r,
                aum_by_bucket=aum_by_bucket,
                targets_by_bucket=targets_by_bucket,
                participation=participation,
                drift_band=drift_band,
            )
            for prefix, fdict in (("db", res["db_flows"]), ("total", res["tot_flows"])):
                for a in LIQUID_ASSET_CLASSES:
                    cols[f"{prefix}_rebal_{win_label}_{a}_usd_b"] = fdict[a]
                cols[f"{prefix}_rebal_{win_label}_equity_total_usd_b"] = sum(fdict[a] for a in EQUITY_ASSET_CLASSES)
                cols[f"{prefix}_rebal_{win_label}_bond_total_usd_b"] = sum(fdict[a] for a in BOND_ASSET_CLASSES)

            for b in ("state_local_db", "private_db"):
                cols[f"{b}_rebal_{win_label}_eq_usd_b"] = res["bucket_eq_flows"][b]
                if win_label == "qtd":
                    cols[f"{b}_eq_target_w"] = res["bucket_eq_target"][b]
                    cols[f"{b}_eq_drift_w"] = res["bucket_eq_drift"][b]

        out = pd.DataFrame(cols, index=dates)
        out.index.name = "Date"

        # Rolling z-scores for headline QTD & MTD equity rebalancing pressure.
        for src_col in (
            "db_rebal_qtd_equity_total_usd_b",
            "total_rebal_qtd_equity_total_usd_b",
            "db_rebal_mtd_equity_total_usd_b",
            "total_rebal_mtd_equity_total_usd_b",
        ):
            if src_col in out.columns:
                out[f"{src_col}_z"] = rolling_zscore(
                    out[src_col],
                    window=z_win,
                    clip=z_clip,
                    min_periods_floor=z_floor,
                    min_periods_divisor=z_div,
                )
        return out

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        out_q = self.config.output_paths.get(
            "quarterly_holdings", str(Path("outputs") / "pension_z1_holdings_quarterly.csv")
        )
        out_d = self.config.output_paths.get(
            "rebalancing_pressure", str(Path("outputs") / "pension_rebalancing_pressure.csv")
        )
        prev_q = self.config.previous_output_paths.get("quarterly_holdings")
        prev_d = self.config.previous_output_paths.get("rebalancing_pressure")

        plan_q = plan_output(self.config.start_date, self.config.end_date, prev_q, date_col="Date")
        plan_d = plan_output(self.config.start_date, self.config.end_date, prev_d, date_col="Date")
        print(f"[pension_rebalancing] Plan quarterly={plan_q.action} | daily={plan_d.action}")
        if save_outputs and plan_q.action == "skip" and plan_d.action == "skip":
            return {"status": "skipped", "plans": {"quarterly_holdings": plan_q, "rebalancing_pressure": plan_d}}

        fetch_start, fetch_end = compute_fetch_window(
            self.config.start_date,
            self.config.end_date,
            [plan_q, plan_d],
            warmup_days=self.config.warmup_days,
        )
        eff_end = fetch_end or effective_end_date(self.config.end_date)
        eff_start = (
            pd.Timestamp(fetch_start or self.config.start_date)
            - pd.Timedelta(days=max(0, int(self.config.warmup_days)))
        ).strftime("%Y-%m-%d")

        z1_raw = self._fetch_z1_quarterly(eff_start, eff_end)
        ppd_yearly = self._load_ppd_yearly_targets()
        sec_yearly = self._load_sec_yearly_targets()
        close_df = self._fetch_proxy_prices(eff_start, eff_end)

        quarterly_df = self.build_quarterly_holdings(z1_raw, ppd_yearly, sec_yearly)
        daily_df = self.build_rebalancing_pressure(quarterly_df, close_df, ppd_yearly, sec_yearly)
        self.last_quarterly_df = quarterly_df
        self.last_daily_df = daily_df

        saved_q = (
            save_or_load_date_csv(quarterly_df, plan_q, out_q, prev_q)
            if save_outputs
            else quarterly_df
        )
        saved_d = (
            save_or_load_date_csv(daily_df, plan_d, out_d, prev_d)
            if save_outputs
            else daily_df
        )
        print(
            f"[pension_rebalancing] Saved quarterly={len(saved_q)} rows -> {out_q} | "
            f"daily={len(saved_d)} rows -> {out_d}"
        )
        return {
            "status": "updated" if (plan_q.action != "skip" or plan_d.action != "skip") else "skipped",
            "quarterly_rows": len(saved_q),
            "daily_rows": len(saved_d),
            "output_paths": {"quarterly_holdings": out_q, "rebalancing_pressure": out_d},
            "quarterly_df": saved_q,
            "daily_df": saved_d,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run PensionRebalancingMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_pension_rebalancing_config

        cfg = to_pension_rebalancing_config(parse_pipeline_config(args.config).pension_rebalancing)
    else:
        cfg = PensionRebalancingConfig()
    summary = PensionRebalancingMonitor(cfg).run()
    print(
        f"[pension_rebalancing] status={summary.get('status')}, "
        f"quarterly_rows={summary.get('quarterly_rows', 0)}, "
        f"daily_rows={summary.get('daily_rows', 0)}"
    )
