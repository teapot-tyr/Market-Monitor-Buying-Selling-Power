from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from module.sentiment_attention_monitor import SentimentAttentionMonitor, SentimentConfig
from util.updating_utils import plan_output, save_or_load_date_csv


@dataclass
class TraditionRSSSentimentConfig:
    """Configuration for tradition_rss_news_sentiment.csv."""

    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    output_path: str = str(Path("outputs") / "tradition_rss_news_sentiment.csv")
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)


class TraditionRSSSentimentMonitor:
    """Builds daily traditional RSS news headline counts & lexicon sentiment on RSS dates."""

    def __init__(self, config: TraditionRSSSentimentConfig):
        self.config = config
        self.last_df: pd.DataFrame = pd.DataFrame()

    def build_signals(self) -> pd.DataFrame:
        if not self.config.sentiment.rss_feeds:
            self.last_df = pd.DataFrame(
                columns=["rss_headline_count", "rss_mean_polarity"],
                index=pd.DatetimeIndex([], name="Date"),
            )
            return self.last_df

        daily = SentimentAttentionMonitor(self.config.sentiment).fetch_rss_sentiment()
        if daily is None or daily.empty:
            self.last_df = pd.DataFrame(
                columns=["rss_headline_count", "rss_mean_polarity"],
                index=pd.DatetimeIndex([], name="Date"),
            )
            return self.last_df

        out = daily.rename(
            columns={
                "news_headline_count": "rss_headline_count",
                "news_mean_polarity": "rss_mean_polarity",
            }
        ).copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        out.index.name = "Date"
        self.last_df = out.sort_index()
        return self.last_df

    def run(self, save_outputs: bool = True) -> Dict[str, object]:
        plan = plan_output(
            self.config.start_date,
            self.config.end_date,
            self.config.previous_output_path,
            date_col="Date",
        )
        print(f"[tradition_rss_news_sentiment] Plan={plan.action} | {plan.reason}")
        if save_outputs and plan.action == "skip":
            return {"status": "skipped", "plan": plan}

        df = self.build_signals()
        saved = (
            save_or_load_date_csv(
                df, plan, self.config.output_path, self.config.previous_output_path
            )
            if save_outputs
            else df
        )
        print(
            f"[tradition_rss_news_sentiment] Saved {len(saved)} rows ({plan.action}) -> "
            f"{self.config.output_path}"
        )
        return {
            "status": plan.action,
            "plan": plan,
            "rows": len(saved),
            "output_path": self.config.output_path,
            "df": saved,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run TraditionRSSSentimentMonitor standalone or from pipeline JSON."
    )
    parser.add_argument("--config", default=None, help="Optional path to pipeline JSON config file.")
    args = parser.parse_args()
    if args.config:
        from config_parser import parse_pipeline_config, to_tradition_rss_sentiment_config

        cfg = to_tradition_rss_sentiment_config(
            parse_pipeline_config(args.config).tradition_rss_news_sentiment
        )
    else:
        cfg = TraditionRSSSentimentConfig()
    summary = TraditionRSSSentimentMonitor(cfg).run()
    print(f"[tradition_rss_news_sentiment] status={summary.get('status')}, rows={summary.get('rows', 0)}")
