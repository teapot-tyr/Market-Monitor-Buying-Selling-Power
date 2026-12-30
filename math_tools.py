from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def rolling_zscore(
    series: pd.Series,
    window: int,
    clip: float = 3.0,
    min_periods_floor: int = 4,
    min_periods_divisor: int = 3,
) -> pd.Series:
    """Compute a clipped trailing rolling z-score over non-null observations."""
    min_p = max(min_periods_floor, window // max(1, min_periods_divisor))
    mean = series.rolling(window, min_periods=min_p).mean()
    std = series.rolling(window, min_periods=min_p).std().replace(0, np.nan)
    return ((series - mean) / std).clip(lower=-clip, upper=clip)


def pct_return(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute percentage change over `periods` without forward-filling missing values."""
    return pd.to_numeric(series, errors="coerce").pct_change(periods, fill_method=None)


def realized_volatility(
    ret_1d: pd.Series,
    window: int = 20,
    min_periods: int = 10,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Annualized rolling realized volatility from daily simple returns."""
    return ret_1d.rolling(window, min_periods=min_periods).std() * np.sqrt(trading_days_per_year)


def dollar_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute daily dollar trading volume (`close * volume`)."""
    return pd.to_numeric(close, errors="coerce") * pd.to_numeric(volume, errors="coerce")


def signed_dollar_flow(shares: pd.Series, close: pd.Series) -> pd.Series:
    """Compute signed primary ETF dollar flow (`ΔShares * Close`)."""
    s = pd.to_numeric(shares, errors="coerce").ffill()
    p = pd.to_numeric(close, errors="coerce").ffill()
    return s.diff() * p


def rolling_sum(series: pd.Series, window: int) -> pd.Series:
    """Compute trailing rolling sum over `window` periods."""
    return series.rolling(window).sum()


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide numerator by denominator, yielding NaN where denominator is 0."""
    return pd.to_numeric(numerator, errors="coerce") / pd.to_numeric(
        denominator, errors="coerce"
    ).replace(0, np.nan)


def safe_spread(left: pd.Series, right: pd.Series) -> pd.Series:
    """Subtract right series from left series as numeric floats."""
    return pd.to_numeric(left, errors="coerce") - pd.to_numeric(right, errors="coerce")


def native_diff(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute `periods`-step difference on non-null native release dates."""
    native = pd.to_numeric(series, errors="coerce").dropna()
    if native.empty:
        return pd.Series(dtype="float64", index=series.index)
    return native.diff(periods)


def native_pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute `periods`-step percentage change on non-null native release dates."""
    native = pd.to_numeric(series, errors="coerce").dropna()
    if native.empty:
        return pd.Series(dtype="float64", index=series.index)
    return native.pct_change(periods, fill_method=None)


def align_to_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex a Date-indexed frame onto business days (`B`) and forward-fill."""
    if df is None or df.empty:
        return pd.DataFrame()
    sorted_df = df.sort_index()
    b_idx = pd.date_range(sorted_df.index.min(), sorted_df.index.max(), freq="B")
    return sorted_df.reindex(b_idx).ffill()


def net_liquidity_balance(
    total_assets: pd.Series,
    tga: pd.Series,
    rrp: pd.Series,
) -> pd.Series:
    """Compute Federal Reserve net liquidity (`total_assets - tga - rrp`)."""
    return (
        pd.to_numeric(total_assets, errors="coerce")
        - pd.to_numeric(tga, errors="coerce")
        - pd.to_numeric(rrp, errors="coerce")
    )


def implied_revaluation(level_series: pd.Series, tx_series: pd.Series) -> pd.Series:
    """Compute implied asset revaluation (`ΔLevel - Transactions`) on native level dates."""
    lvl = pd.to_numeric(level_series, errors="coerce").dropna()
    if lvl.empty:
        return pd.Series(dtype="float64", index=level_series.index)
    tx = pd.to_numeric(tx_series, errors="coerce").reindex(lvl.index)
    return lvl.diff() - tx


def tx_pct_of_prior_level(level_series: pd.Series, tx_series: pd.Series) -> pd.Series:
    """Compute transactions scaled by prior-period asset level (`Tx_t / Level_{t-1}`)."""
    lvl = pd.to_numeric(level_series, errors="coerce").dropna()
    if lvl.empty:
        return pd.Series(dtype="float64", index=level_series.index)
    tx = pd.to_numeric(tx_series, errors="coerce").reindex(lvl.index)
    return safe_ratio(tx, lvl.shift(1))


def batch_safe_ratios(
    df: pd.DataFrame,
    specs: Tuple[Tuple[str, str, str], ...],
) -> pd.DataFrame:
    """Compute `{out_col: num / den}` columns for all `(num, den, out_col)` specs present in `df`."""
    cols = {
        out_col: safe_ratio(df[num_col], df[den_col])
        for num_col, den_col, out_col in specs
        if {num_col, den_col}.issubset(df.columns)
    }
    return pd.DataFrame(cols, index=df.index) if cols else pd.DataFrame(index=df.index)
