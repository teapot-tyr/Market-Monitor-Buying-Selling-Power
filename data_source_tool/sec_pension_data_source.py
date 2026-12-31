from __future__ import annotations

import argparse
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests


DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH = "data_source_tool/sec_pension_source_config.json"
CANONICAL_SEC_BUCKETS = (
    "equity_domestic",
    "equity_intl",
    "equity_total",
    "bond_treasury",
    "bond_corporate",
    "bond_total",
    "cash",
    "alternatives",
)
XBLRI_NS = "http://www.xbrl.org/2003/instance"
XBRLDI_NS = "http://xbrl.org/2006/xbrldi"

TAG_FAIR_VALUE = "DefinedBenefitPlanFairValueOfPlanAssets"
TAG_TARGET_ALLOC = "DefinedBenefitPlanPlanAssetsTargetAllocationPercentage"
TAG_ACTUAL_ALLOC = "DefinedBenefitPlanWeightedAverageAssetAllocations"
TARGET_TAGS = frozenset({TAG_FAIR_VALUE, TAG_TARGET_ALLOC, TAG_ACTUAL_ALLOC})


@dataclass
class SECPensionSourceConfig:
    """Static SEC EDGAR endpoints, User-Agent/email, CIK catalog, and XBRL mapping config."""

    user_agent_app: str = "PensionRebalancingMonitor/1.0"
    contact_email: str = ""
    contact_email_env: str = "SEC_CONTACT_EMAIL"
    submissions_url_template: str = "https://data.sec.gov/submissions/CIK{cik}.json"
    archives_base_url: str = "https://www.sec.gov/Archives/edgar/data"
    min_request_interval_sec: float = 0.25
    request_timeout: int = 30
    max_retries: int = 3
    retry_backoff_sec: float = 1.0
    max_filings_per_cik: int = 4
    min_sponsors_per_year: int = 5
    refresh_after_days: int = 30
    raw_output_dir: str = str(Path("inputs") / "data")
    raw_allocations_filename: str = "sec_pension_allocations_raw.csv"
    cik_catalog: List[Dict[str, str]] = field(default_factory=list)
    asset_member_patterns: Dict[str, List[str]] = field(default_factory=dict)
    us_location_members: List[str] = field(default_factory=list)
    foreign_location_members: List[str] = field(default_factory=list)
    opeb_plan_members: List[str] = field(default_factory=list)
    pension_plan_members: List[str] = field(default_factory=list)
    config_path: Optional[str] = field(default=None, repr=False)

    def resolved_user_agent(self) -> str:
        app = str(self.user_agent_app or "PensionRebalancingMonitor/1.0").strip()
        email = str(self.contact_email or "").strip()
        if not email and self.contact_email_env:
            email = os.environ.get(str(self.contact_email_env).strip(), "").strip()
        return f"{app} {email}".strip() if email else app


def load_sec_pension_source_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> SECPensionSourceConfig:
    """Load SEC EDGAR pension source configuration from JSON and apply optional overrides."""
    defaults = SECPensionSourceConfig()
    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = None
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"SEC pension source config not found: {p}")
        resolved_path = p
    else:
        resolved_path = next(
            (
                p
                for p in (
                    Path(DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH),
                    Path(__file__).resolve().parent / "sec_pension_source_config.json",
                )
                if p.is_file()
            ),
            None,
        )

    if resolved_path is not None:
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"SEC pension config {resolved_path} must be a JSON object.")
        data.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None and hasattr(defaults, k):
                data[k] = v

    valid = {k: v for k, v in data.items() if hasattr(defaults, k) and k != "config_path"}
    cfg = SECPensionSourceConfig(**valid)
    cfg.config_path = str(resolved_path) if resolved_path is not None else None
    return cfg


def _normalize_cik(cik: str) -> str:
    digits = re.sub(r"\D+", "", str(cik))
    if not digits:
        raise ValueError(f"Invalid CIK value: {cik!r}")
    return digits.zfill(10)


class SECPensionDataSource:
    """Standalone SEC EDGAR 10-K XBRL puller for corporate DB pension ASC 715 allocations."""

    def __init__(self, config: Optional[SECPensionSourceConfig] = None):
        self.config = config or load_sec_pension_source_config()
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.config.resolved_user_agent(),
                "Accept-Encoding": "gzip, deflate",
            }
        )
        self._last_request_ts: float = 0.0
        self._compiled_patterns: List[Tuple[str, re.Pattern[str]]] = [
            (bucket, re.compile(pat, re.I))
            for bucket, pats in self.config.asset_member_patterns.items()
            for pat in pats
            if str(pat).strip()
        ]

    @property
    def raw_allocations_path(self) -> Path:
        return Path(self.config.raw_output_dir) / self.config.raw_allocations_filename

    def _throttle(self) -> None:
        min_gap = max(0.0, float(self.config.min_request_interval_sec))
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < min_gap:
            time.sleep(min_gap - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, url: str) -> requests.Response:
        retries = max(1, int(self.config.max_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                self._throttle()
                resp = self.session.get(url, timeout=self.config.request_timeout)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(float(self.config.retry_backoff_sec) * (2.0 ** attempt))
        raise RuntimeError(f"SEC EDGAR request failed for {url}: {last_exc}") from last_exc

    def _classify_asset_member(self, member_name: str) -> Optional[str]:
        if not member_name:
            return None
        for bucket, pat in self._compiled_patterns:
            if pat.search(member_name):
                return bucket
        return None

    def _is_relevant_plan_context(self, dims: Dict[str, str]) -> Tuple[bool, str]:
        """Filter out OPEB and foreign-only plans; return (keep, location_tag)."""
        plan_type = dims.get("RetirementPlanTypeAxis", "")
        if plan_type:
            if any(opeb.lower() in plan_type.lower() for opeb in self.config.opeb_plan_members):
                return False, "opeb"
            if self.config.pension_plan_members and not any(
                p.lower() in plan_type.lower() for p in self.config.pension_plan_members
            ):
                # Keep untyped/generic pension members; drop clearly unrelated postretirement ones.
                if "otherpostretirement" in plan_type.lower() or "opeb" in plan_type.lower():
                    return False, "opeb"

        loc = dims.get("RetirementPlanSponsorLocationAxis", "") or dims.get("StatementGeographicalAxis", "")
        if loc:
            if any(f.lower() == loc.lower() or f.lower() in loc.lower() for f in self.config.foreign_location_members):
                return False, "foreign"
            if any(u.lower() == loc.lower() or u.lower() in loc.lower() for u in self.config.us_location_members):
                return True, "us"
            return True, "other_loc"
        return True, "unspecified"

    def parse_xbrl_instance_xml(
        self,
        xml_bytes: bytes,
        cik: str,
        ticker: str,
        company_name: str,
        accession: str,
        filing_date: str,
        report_date: str,
    ) -> List[Dict[str, Any]]:
        """Parse one 10-K XBRL instance XML into normalized ASC 715 pension allocation rows."""
        root = ET.fromstring(xml_bytes)
        contexts: Dict[str, Tuple[str, Dict[str, str]]] = {}
        for ctx in root.findall(f"{{{XBLRI_NS}}}context"):
            cid = ctx.attrib.get("id", "")
            period = ctx.find(f"{{{XBLRI_NS}}}period")
            instant = ""
            if period is not None:
                inst_el = period.find(f"{{{XBLRI_NS}}}instant")
                if inst_el is not None and inst_el.text:
                    instant = inst_el.text.strip()
            dims: Dict[str, str] = {}
            seg = ctx.find(f".//{{{XBLRI_NS}}}segment")
            if seg is not None:
                for em in seg.findall(f"{{{XBRLDI_NS}}}explicitMember"):
                    dim = em.attrib.get("dimension", "").split(":")[-1]
                    val = (em.text or "").split(":")[-1]
                    if dim and val:
                        dims[dim] = val
            contexts[cid] = (instant, dims)

        target_year = report_date[:4] if report_date else ""
        # Collect facts per (period_date, location_tag)
        buckets_fv: Dict[Tuple[str, str], float] = {}
        buckets_trgt: Dict[Tuple[str, str, str], List[float]] = {}
        buckets_actl: Dict[Tuple[str, str, str], List[float]] = {}
        asset_fv_by_bucket: Dict[Tuple[str, str, str], float] = {}

        for el in root:
            tag = el.tag.split("}")[-1]
            if tag not in TARGET_TAGS:
                continue
            raw_val = (el.text or "").strip()
            if not raw_val:
                continue
            try:
                num = float(raw_val)
            except ValueError:
                continue
            cid = el.attrib.get("contextRef", "")
            instant, dims = contexts.get(cid, ("", {}))
            if not instant:
                continue
            # Prefer report year facts (and skip prior-year duplicates inside the same filing).
            if target_year and not instant.startswith(target_year):
                continue
            keep, loc_tag = self._is_relevant_plan_context(dims)
            if not keep:
                continue

            # Skip fair-value hierarchy level breakdown rows to prevent double-counting.
            if "FairValueByFairValueHierarchyLevelAxis" in dims:
                continue

            asset_member = dims.get("DefinedBenefitPlanByPlanAssetCategoriesAxis", "")
            # Normalize any value reported as percentage 0..100 into 0..1 for allocation tags.
            if tag in {TAG_TARGET_ALLOC, TAG_ACTUAL_ALLOC} and abs(num) > 1.5:
                num = num / 100.0

            if tag == TAG_FAIR_VALUE:
                if not asset_member:
                    # Total plan assets: prefer explicit US Pension DB plan over unspecified.
                    key = (instant, loc_tag)
                    prev = buckets_fv.get(key)
                    if prev is None or num > prev:
                        buckets_fv[key] = num
                else:
                    canonical = self._classify_asset_member(asset_member)
                    if canonical:
                        key_a = (instant, loc_tag, canonical)
                        asset_fv_by_bucket[key_a] = asset_fv_by_bucket.get(key_a, 0.0) + num
            elif tag == TAG_TARGET_ALLOC and asset_member:
                canonical = self._classify_asset_member(asset_member)
                if canonical:
                    buckets_trgt.setdefault((instant, loc_tag, canonical), []).append(num)
            elif tag == TAG_ACTUAL_ALLOC and asset_member:
                canonical = self._classify_asset_member(asset_member)
                if canonical:
                    buckets_actl.setdefault((instant, loc_tag, canonical), []).append(num)

        # Pick best location slice: 'us' > 'unspecified' > 'other_loc'
        all_locs = {k[1] for k in buckets_fv} | {k[1] for k in buckets_trgt} | {k[1] for k in buckets_actl}
        if not all_locs:
            return []
        chosen_loc = "us" if "us" in all_locs else ("unspecified" if "unspecified" in all_locs else sorted(all_locs)[0])

        all_periods = sorted(
            {k[0] for k in buckets_fv if k[1] == chosen_loc}
            | {k[0] for k in buckets_trgt if k[1] == chosen_loc}
            | {k[0] for k in buckets_actl if k[1] == chosen_loc}
        )
        if not all_periods:
            return []
        period = all_periods[-1]
        fv_total = float(buckets_fv.get((period, chosen_loc), np.nan))

        row: Dict[str, Any] = {
            "cik": cik,
            "ticker": ticker,
            "company_name": company_name,
            "accession": accession,
            "filing_date": filing_date,
            "report_date": report_date or period,
            "fy": int((report_date or period)[:4]),
            "location_tag": chosen_loc,
            "fair_value_plan_assets_usd": fv_total,
        }

        # Aggregate target weights (average min/max range facts when a bucket has RangeAxis bounds).
        trgt_sum = 0.0
        has_trgt = False
        actl_sum = 0.0
        has_actl = False
        for b in CANONICAL_SEC_BUCKETS:
            t_vals = buckets_trgt.get((period, chosen_loc, b), [])
            if t_vals:
                val = float(np.mean(t_vals))
                row[f"{b}_trgt"] = max(0.0, val)
                trgt_sum += row[f"{b}_trgt"]
                has_trgt = True
            else:
                row[f"{b}_trgt"] = np.nan

            a_vals = buckets_actl.get((period, chosen_loc, b), [])
            if a_vals:
                val = float(np.mean(a_vals))
                row[f"{b}_actl"] = max(0.0, val)
                actl_sum += row[f"{b}_actl"]
                has_actl = True
            elif fv_total and pd.notna(fv_total) and fv_total > 0 and (period, chosen_loc, b) in asset_fv_by_bucket:
                # Fallback actual weight derived directly from asset-category fair values.
                val = float(asset_fv_by_bucket[(period, chosen_loc, b)]) / fv_total
                row[f"{b}_actl"] = max(0.0, val)
                actl_sum += row[f"{b}_actl"]
                has_actl = True
            else:
                row[f"{b}_actl"] = np.nan

        row["total_reported_trgt"] = trgt_sum if has_trgt else np.nan
        row["total_reported_actl"] = actl_sum if has_actl else np.nan
        if not has_trgt and not has_actl:
            return []
        return [row]

    def _find_xbrl_instance_url(self, cik_int: str, accession_nodash: str, primary_doc: str) -> Optional[str]:
        base = f"{self.config.archives_base_url.rstrip('/')}/{cik_int}/{accession_nodash}"
        if primary_doc and primary_doc.lower().endswith(".htm"):
            stem = primary_doc[:-4]
            candidate = f"{base}/{stem}_htm.xml"
            return candidate
        idx_resp = self._get(f"{base}/index.json")
        items = idx_resp.json().get("directory", {}).get("item", [])
        for it in items:
            name = str(it.get("name", ""))
            if name.endswith("_htm.xml"):
                return f"{base}/{name}"
        return None

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.is_file():
            return False
        max_age = max(0, int(self.config.refresh_after_days))
        if max_age == 0:
            return True
        age_days = (time.time() - path.stat().st_mtime) / 86400.0
        return age_days < max_age

    def fetch_allocations(self, force_refresh: bool = False) -> pd.DataFrame:
        """Incrementally fetch 10-K XBRL ASC 715 pension allocations for configured CIK catalog."""
        out_path = self.raw_allocations_path
        existing_df = pd.read_csv(out_path) if out_path.is_file() else pd.DataFrame()
        cached_accessions: set[str] = (
            set(existing_df["accession"].astype(str))
            if not existing_df.empty and "accession" in existing_df.columns
            else set()
        )

        new_rows: List[Dict[str, Any]] = []
        max_n = max(1, int(self.config.max_filings_per_cik))
        for entry in self.config.cik_catalog:
            cik_raw = entry.get("cik", "")
            if not cik_raw:
                continue
            cik = _normalize_cik(cik_raw)
            cik_int = str(int(cik))
            ticker = str(entry.get("ticker", "")).strip().upper()
            name = str(entry.get("name", "")).strip()
            try:
                sub_url = self.config.submissions_url_template.format(cik=cik)
                sub = self._get(sub_url).json()
                recent = sub.get("filings", {}).get("recent", {})
                forms = recent.get("form", [])
                accs = recent.get("accessionNumber", [])
                fdates = recent.get("filingDate", [])
                rdates = recent.get("reportDate", [])
                docs = recent.get("primaryDocument", [])
            except Exception as exc:
                print(f"[sec_pension_data_source] Skipping {ticker or cik}: submissions error ({exc})")
                continue

            pulled = 0
            for form, acc, fdate, rdate, doc in zip(forms, accs, fdates, rdates, docs):
                if form != "10-K":
                    continue
                if pulled >= max_n:
                    break
                pulled += 1
                acc_nodash = str(acc).replace("-", "")
                if not force_refresh and acc_nodash in cached_accessions:
                    continue
                xml_url = self._find_xbrl_instance_url(cik_int, acc_nodash, str(doc))
                if not xml_url:
                    continue
                try:
                    xml_resp = self._get(xml_url)
                    parsed = self.parse_xbrl_instance_xml(
                        xml_bytes=xml_resp.content,
                        cik=cik,
                        ticker=ticker,
                        company_name=name or str(sub.get("name", "")),
                        accession=acc_nodash,
                        filing_date=str(fdate),
                        report_date=str(rdate),
                    )
                    new_rows.extend(parsed)
                except Exception as exc:
                    print(f"[sec_pension_data_source] Failed parsing {ticker or cik} ({acc_nodash}): {exc}")

        if new_rows:
            inc_df = pd.DataFrame(new_rows)
            combined = pd.concat([existing_df, inc_df], ignore_index=True) if not existing_df.empty else inc_df
            combined = combined.drop_duplicates(subset=["cik", "accession"], keep="last")
        else:
            combined = existing_df.copy()

        if not combined.empty:
            combined = combined.sort_values(["fy", "ticker", "cik"]).reset_index(drop=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            combined.to_csv(out_path, index=False)
        return combined

    def load_or_fetch_allocations(self, force_refresh: bool = False) -> pd.DataFrame:
        """Load cached sec_pension_allocations_raw.csv when fresh; otherwise fetch incrementally."""
        out_path = self.raw_allocations_path
        if not force_refresh and self._is_cache_fresh(out_path):
            df = pd.read_csv(out_path)
            if not df.empty:
                return df
        return self.fetch_allocations(force_refresh=force_refresh)

    def summarize_yearly_weights(
        self,
        sponsor_df: Optional[pd.DataFrame] = None,
        suffix: str = "_trgt",
        min_reported_sum: float = 0.5,
        max_reported_sum: float = 1.25,
        min_sponsors_per_year: Optional[int] = None,
    ) -> pd.DataFrame:
        """Aggregate sponsor-level SEC DB allocations to AUM-weighted annual weights (eq/bond/cash/alts)."""
        df = sponsor_df.copy() if sponsor_df is not None else self.load_or_fetch_allocations()
        if df.empty:
            return pd.DataFrame()

        sum_col = "total_reported_trgt" if suffix == "_trgt" else "total_reported_actl"
        if sum_col not in df.columns:
            return pd.DataFrame()

        valid = df.copy()
        valid[sum_col] = pd.to_numeric(valid[sum_col], errors="coerce")
        valid = valid[(valid[sum_col] >= min_reported_sum) & (valid[sum_col] <= max_reported_sum)]
        if valid.empty:
            return pd.DataFrame()

        # Map SEC buckets (incl. equity_total & bond_total) into the 7 canonical asset classes.
        rows: List[Dict[str, Any]] = []
        min_sponsors = (
            max(1, int(min_sponsors_per_year))
            if min_sponsors_per_year is not None
            else max(1, int(self.config.min_sponsors_per_year))
        )
        for fy, grp in valid.groupby("fy", sort=True):
            if len(grp) < min_sponsors:
                continue
            aum = pd.to_numeric(grp.get("fair_value_plan_assets_usd", pd.Series(np.nan, index=grp.index)), errors="coerce")
            aum = aum.where(aum > 0.0, np.nan)
            use_aum = aum.notna().sum() >= 1
            weights = aum.fillna(0.0).to_numpy(dtype=float) if use_aum else np.ones(len(grp), dtype=float)
            denom = float(weights.sum())
            if denom <= 0.0:
                continue

            # Derive domestic vs intl split from sponsors that report it explicitly.
            dom_s = pd.to_numeric(grp.get(f"equity_domestic{suffix}", np.nan), errors="coerce").fillna(0.0)
            intl_s = pd.to_numeric(grp.get(f"equity_intl{suffix}", np.nan), errors="coerce").fillna(0.0)
            eq_tot_s = pd.to_numeric(grp.get(f"equity_total{suffix}", np.nan), errors="coerce").fillna(0.0)
            dom_ratio_num = float(np.dot(dom_s.to_numpy(dtype=float), weights))
            intl_ratio_num = float(np.dot(intl_s.to_numpy(dtype=float), weights))
            us_eq_share = (
                dom_ratio_num / (dom_ratio_num + intl_ratio_num)
                if (dom_ratio_num + intl_ratio_num) > 0.0
                else 0.65
            )
            eq_dom_total = dom_s + eq_tot_s * us_eq_share
            eq_intl_total = intl_s + eq_tot_s * (1.0 - us_eq_share)

            tr_s = pd.to_numeric(grp.get(f"bond_treasury{suffix}", np.nan), errors="coerce").fillna(0.0)
            corp_s = pd.to_numeric(grp.get(f"bond_corporate{suffix}", np.nan), errors="coerce").fillna(0.0)
            b_tot_s = pd.to_numeric(grp.get(f"bond_total{suffix}", np.nan), errors="coerce").fillna(0.0)
            cash_s = pd.to_numeric(grp.get(f"cash{suffix}", np.nan), errors="coerce").fillna(0.0)
            alt_s = pd.to_numeric(grp.get(f"alternatives{suffix}", np.nan), errors="coerce").fillna(0.0)

            rec: Dict[str, Any] = {
                "fy": int(fy),
                "sponsor_count": int(len(grp)),
                "weight_method": "aum_weighted" if use_aum else "equal_weighted",
                "equity_domestic": max(0.0, float(np.dot(eq_dom_total.to_numpy(dtype=float), weights) / denom)),
                "equity_intl": max(0.0, float(np.dot(eq_intl_total.to_numpy(dtype=float), weights) / denom)),
                "bond_treasury": max(0.0, float(np.dot(tr_s.to_numpy(dtype=float), weights) / denom)),
                "bond_corporate": max(0.0, float(np.dot(corp_s.to_numpy(dtype=float), weights) / denom)),
                "bond_core": max(0.0, float(np.dot(b_tot_s.to_numpy(dtype=float), weights) / denom)),
                "cash": max(0.0, float(np.dot(cash_s.to_numpy(dtype=float), weights) / denom)),
                "alternatives": max(0.0, float(np.dot(alt_s.to_numpy(dtype=float), weights) / denom)),
            }
            tot = sum(
                rec[k]
                for k in (
                    "equity_domestic",
                    "equity_intl",
                    "bond_treasury",
                    "bond_corporate",
                    "bond_core",
                    "cash",
                    "alternatives",
                )
            )
            if tot > 0.0:
                for k in (
                    "equity_domestic",
                    "equity_intl",
                    "bond_treasury",
                    "bond_corporate",
                    "bond_core",
                    "cash",
                    "alternatives",
                ):
                    rec[k] = rec[k] / tot
            rows.append(rec)

        return pd.DataFrame(rows).sort_values("fy").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pull ASC 715 corporate DB pension allocations from SEC EDGAR 10-K XBRL into inputs/data/."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH,
        help=f"Path to SEC pension source config JSON (default: {DEFAULT_SEC_PENSION_SOURCE_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-parse cached 10-K accessions even if already stored in raw CSV.",
    )
    args = parser.parse_args()
    cfg = load_sec_pension_source_config(args.config)
    src = SECPensionDataSource(cfg)
    df = src.fetch_allocations(force_refresh=args.refresh)
    yearly = src.summarize_yearly_weights(df, suffix="_trgt")
    print(f"[sec_pension_data_source] Saved {len(df)} filing rows -> {src.raw_allocations_path}")
    if not yearly.empty:
        print("[sec_pension_data_source] Latest AUM-weighted corporate DB target weights:")
        print(yearly.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
