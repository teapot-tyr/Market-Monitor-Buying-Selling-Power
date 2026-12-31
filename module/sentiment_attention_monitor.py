from __future__ import annotations

import datetime as dt
import re
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None

try:
    from pytrends.request import TrendReq
except ImportError:
    TrendReq = None


@dataclass
class SentimentConfig:
    keywords: List[str] = field(default_factory=list)
    timeframe: str = "now 7-d"
    geo: str = "US"
    # Set True only when not hitting Google Trends rate limits
    enable_google_trends: bool = False
    trends_sleep_sec: float = 3.0
    rss_feeds: Dict[str, str] = field(default_factory=dict)
    positive_words: List[str] = field(default_factory=list)
    negative_words: List[str] = field(default_factory=list)
    request_timeout: int = 15
    user_agent: str = "Mozilla/5.0 (compatible; FlowMonitor/1.0)"
    z_window: int = 30
    z_min_periods: int = 3
    z_clip: float = 3.0


class SentimentAttentionMonitor:
    def __init__(self, config: SentimentConfig):
        self.config = config
        self._pos_words = {str(w).strip().lower() for w in config.positive_words if str(w).strip()}
        self._neg_words = {str(w).strip().lower() for w in config.negative_words if str(w).strip()}

    def fetch_google_trends(self) -> pd.DataFrame:
        """Fetch search interest via pytrends with rate-limit protection."""
        if not self.config.enable_google_trends:
            print("[INFO] Google Trends disabled (`enable_google_trends=False`); using RSS feeds.")
            return pd.DataFrame()

        if TrendReq is None:
            print("[INFO] `pytrends` not installed; skipping Google Trends.")
            return pd.DataFrame()

        try:
            pytrends = TrendReq(hl="en-US", tz=360, retries=1, backoff_factor=1.0)
            frames: List[pd.DataFrame] = []
            for i in range(0, len(self.config.keywords), 5):
                if i > 0 and self.config.trends_sleep_sec > 0:
                    time.sleep(self.config.trends_sleep_sec)
                batch = self.config.keywords[i : i + 5]
                pytrends.build_payload(batch, timeframe=self.config.timeframe, geo=self.config.geo)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=FutureWarning,
                        message=".*Downcasting object dtype arrays on .fillna.*",
                    )
                    df = pytrends.interest_over_time()
                if df is not None and not df.empty:
                    df = df.drop(columns=[c for c in ["isPartial"] if c in df.columns])
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    num_batch = pd.DataFrame(index=df.index)
                    for col in df.columns:
                        num_batch[col] = pd.to_numeric(df[col], errors="coerce")
                    frames.append(num_batch)
            if not frames:
                return pd.DataFrame()
            out = pd.concat(frames, axis=1).sort_index()
            out = out[~out.index.duplicated(keep="last")]
            daily = out.resample("1D").mean()
            daily.index = daily.index.normalize()
            return daily
        except Exception as exc:
            print(f"[WARN] Google Trends rate-limited/unavailable, continuing with RSS: {exc}")
            return pd.DataFrame()

    def _score_headline(self, text: str) -> float:
        tokens = re.findall(r"[a-zA-Z\-]+", text.lower())
        if not tokens:
            return 0.0
        pos = sum(1 for tok in tokens if tok in self._pos_words)
        neg = sum(1 for tok in tokens if tok in self._neg_words)
        if pos + neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)

    def fetch_rss_sentiment(self) -> pd.DataFrame:
        """Fetch RSS/XML news feeds and aggregate daily headline count & polarity."""
        if requests is None:
            print("[INFO] `requests` not installed; skipping RSS feeds.")
            return pd.DataFrame()

        records: List[Dict[str, object]] = []
        headers = {"User-Agent": self.config.user_agent}

        for source_name, url in self.config.rss_feeds.items():
            try:
                resp = requests.get(url, headers=headers, timeout=self.config.request_timeout)
                resp.raise_for_status()
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item"):
                    title = (item.findtext("title") or "").strip()
                    pub_date_raw = (item.findtext("pubDate") or "").strip()
                    parsed_dt = pd.to_datetime(pub_date_raw, errors="coerce")
                    if pd.isna(parsed_dt):
                        parsed_dt = pd.Timestamp(dt.datetime.now(dt.timezone.utc))
                    day = pd.Timestamp(parsed_dt).tz_localize(None).normalize()
                    records.append(
                        {
                            "date": day,
                            "source": source_name,
                            "title": title,
                            "polarity": self._score_headline(title),
                        }
                    )
            except Exception as exc:
                print(f"[WARN] RSS feed {source_name} failed: {exc}")

        if not records:
            return pd.DataFrame()

        items_df = pd.DataFrame(records)
        daily = items_df.groupby("date").agg(
            news_headline_count=("title", "count"),
            news_mean_polarity=("polarity", "mean"),
        )
        daily.index = pd.to_datetime(daily.index).normalize()
        return daily.sort_index()

    def run(self) -> pd.DataFrame:
        trends_df = self.fetch_google_trends()
        news_df = self.fetch_rss_sentiment()

        start_ts = min(
            [s.index.min() for s in [trends_df, news_df] if not s.empty],
            default=None,
        )
        end_ts = max(
            [s.index.max() for s in [trends_df, news_df] if not s.empty],
            default=None,
        )
        if start_ts is None or end_ts is None:
            return pd.DataFrame()

        daily_idx = pd.date_range(start=start_ts, end=end_ts, freq="1D")
        panel = pd.DataFrame(index=daily_idx)

        if not trends_df.empty:
            aligned_trends = trends_df.reindex(daily_idx)
            gt_cols = []
            for col in aligned_trends.columns:
                clean_col = re.sub(r"[^a-zA-Z0-9]+", "_", col.lower()).strip("_")
                out_col = f"gtrends_{clean_col}"
                panel[out_col] = pd.to_numeric(aligned_trends[col], errors="coerce")
                gt_cols.append(out_col)
            panel["gtrends_mean_attention"] = panel[gt_cols].mean(axis=1)

        if not news_df.empty:
            aligned_news = news_df.reindex(daily_idx)
            panel["news_headline_count"] = (
                pd.to_numeric(aligned_news["news_headline_count"], errors="coerce").fillna(0.0)
            )
            panel["news_mean_polarity"] = pd.to_numeric(
                aligned_news["news_mean_polarity"], errors="coerce"
            )

        for col in [c for c in panel.columns if pd.api.types.is_numeric_dtype(panel[c])]:
            s = pd.to_numeric(panel[col], errors="coerce")
            roll_mean = s.rolling(self.config.z_window, min_periods=self.config.z_min_periods).mean()
            roll_std = (
                s.rolling(self.config.z_window, min_periods=self.config.z_min_periods)
                .std()
                .replace(0, np.nan)
            )
            panel[f"{col}_z"] = ((s - roll_mean) / roll_std).clip(
                -self.config.z_clip, self.config.z_clip
            )

        return panel


if __name__ == "__main__":
    sm = SentimentAttentionMonitor(SentimentConfig())
    out = sm.run()
    print(out.tail(10).to_string())