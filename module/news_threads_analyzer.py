from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from data_source_tool.crawl4ai_news_threads_crawler import (
    Crawl4AICrawlerConfig,
    Crawl4AINewsThreadsCrawler,
    build_item_text,
    compute_item_hash,
)
from util.updating_utils import inspect_previous_output, resolve_update_window


SENTIMENT_LABELS_COLUMNS: Tuple[str, ...] = (
    "item_hash",
    "source",
    "pull_method",
    "first_seen_date",
    "scored_at",
)

DAILY_NSSI_COLUMNS: Tuple[str, ...] = (
    "Date",
    "model",
    "news_nssi",
    "threads_nssi",
    "url_nssi",
    "keyword_nssi",
    "combined_nssi",
    "news_count",
    "threads_count",
    "url_count",
    "keyword_count",
    "total_count",
    "active_sources",
    "total_source_weight",
)

PER_SOURCE_NSSI_COLUMNS: Tuple[str, ...] = (
    "Date",
    "model",
    "source",
    "pull_method",
    "kind",
    "source_weight",
    "item_count",
    "pos_count",
    "neg_count",
    "neu_count",
    "weight_sum",
    "nssi",
)


def compute_thread_weight(upvotes: Any, comment_count: Any) -> float:
    """Compute thread engagement weight w_i = 1 + ln(1 + upvotes_i + comments_i)."""
    def _safe_nonneg(val: Any) -> float:
        if val is None or isinstance(val, bool):
            return 0.0
        try:
            num = float(val)
        except (TypeError, ValueError):
            return 0.0
        if pd.isna(num) or num < 0:
            return 0.0
        return num

    u = _safe_nonneg(upvotes)
    c = _safe_nonneg(comment_count)
    return 1.0 + math.log1p(u + c)


def model_label_column(model_key: str) -> str:
    """Return standardized record/Parquet column name for a model's {-1, 0, +1} label."""
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", str(model_key).strip().lower()).strip("_")
    return f"label_{clean}"


def normalize_sentiment_label(raw_label: Any) -> Optional[int]:
    """Normalize model output labels (text or numeric) into {-1, 0, +1}."""
    if raw_label is None or isinstance(raw_label, bool):
        return None
    if isinstance(raw_label, (int, float)):
        val = float(raw_label)
        if pd.isna(val):
            return None
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0

    token = str(raw_label).strip().lower()
    if not token:
        return None
    if token in {"+1", "1", "pos", "positive", "bull", "bullish", "label_2"}:
        return 1
    if token in {"-1", "neg", "negative", "bear", "bearish", "label_0"}:
        return -1
    if token in {"0", "neu", "neutral", "label_1"}:
        return 0
    if "positive" in token:
        return 1
    if "negative" in token:
        return -1
    if "neutral" in token:
        return 0
    return None


def _resolve_gemini_api_key(model_cfg: SentimentModelConfig) -> Optional[str]:
    if model_cfg.api_key and str(model_cfg.api_key).strip():
        return str(model_cfg.api_key).strip()
    if model_cfg.api_key_env:
        env_val = os.environ.get(str(model_cfg.api_key_env).strip())
        if env_val and env_val.strip():
            return env_val.strip()
    return None


def _parse_gemini_batch_json(raw_text: str, expected_count: int) -> List[Optional[int]]:
    """Parse Gemini JSON response list [{"id": 0, "sentiment": 1}, ...] into ordered labels."""
    out: List[Optional[int]] = [None] * expected_count
    if not raw_text:
        return out

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            return out
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return out

    if isinstance(parsed, dict) and "items" in parsed:
        parsed = parsed["items"]
    if not isinstance(parsed, list):
        return out

    for idx, entry in enumerate(parsed):
        if isinstance(entry, dict):
            raw_id = entry.get("id", idx)
            try:
                pos = int(raw_id)
            except (TypeError, ValueError):
                pos = idx
            if 0 <= pos < expected_count:
                raw_val = entry.get("sentiment")
                if raw_val is None:
                    raw_val = entry.get("label")
                out[pos] = normalize_sentiment_label(raw_val)
        elif 0 <= idx < expected_count:
            out[idx] = normalize_sentiment_label(entry)
    return out


@dataclass
class SentimentModelConfig:
    """Configuration for a single sentiment scoring model/method."""

    name: str
    backend: str  # "huggingface" or "gemini"
    model_name: str
    enabled: bool = True
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    batch_size: int = 16
    max_chars: int = 1500
    timeout_sec: int = 30
    max_retries: int = 3
    retry_backoff_sec: float = 1.5


@dataclass
class NewsThreadsAnalyzerConfig:
    """Configuration for NewsThreadsAnalyzer (populated via config_parser / JSON config)."""

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    previous_output_path: Optional[str] = None
    nssi_output_path: Optional[str] = None
    per_source_previous_output_path: Optional[str] = None
    per_source_nssi_output_path: Optional[str] = None
    sentiment_labels_path: Optional[str] = None
    log_path: Optional[str] = None
    models: Dict[str, SentimentModelConfig] = field(default_factory=dict)
    crawler: Crawl4AICrawlerConfig = field(default_factory=Crawl4AICrawlerConfig)


class NewsThreadsAnalyzer:
    """
    Pipeline module managed by main.py that invokes Crawl4AINewsThreadsCrawler,
    consumes deduplicated items solely from crawl4ai_items_history.parquet, scores
    sentiment into a separate labels archive, and generates daily/combined NSSI.
    """

    def __init__(
        self,
        config: NewsThreadsAnalyzerConfig,
        crawler_cls: Any = Crawl4AINewsThreadsCrawler,
        crawler_factory: Any = None,
        http_get: Any = None,
        hf_pipeline_factory: Optional[Callable[[SentimentModelConfig], Any]] = None,
        gemini_client_factory: Optional[Callable[[str], Any]] = None,
        scorers: Optional[Dict[str, Callable[[SentimentModelConfig, List[str]], List[Optional[int]]]]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        self.config = config
        self._crawler_cls = crawler_cls
        self._crawler_factory = crawler_factory
        self._http_get = http_get
        self._hf_pipeline_factory = hf_pipeline_factory
        self._gemini_client_factory = gemini_client_factory
        self._custom_scorers = scorers or {}
        self._sleep = sleep_fn or time.sleep
        self._hf_pipeline_cache: Dict[str, Any] = {}
        self._run_events: List[str] = []

    def _resolved_crawler_config(self) -> Crawl4AICrawlerConfig:
        base = self.config.crawler
        return replace(
            base,
            start_date=self.config.start_date if self.config.start_date is not None else base.start_date,
            end_date=self.config.end_date if self.config.end_date is not None else base.end_date,
        )

    def load_sentiment_labels(self, labels_path: Optional[str] = None) -> pd.DataFrame:
        """Load analyzer's separate sentiment-label Parquet store if present."""
        target = labels_path or self.config.sentiment_labels_path
        if not target:
            return pd.DataFrame(columns=list(SENTIMENT_LABELS_COLUMNS))
        path = Path(target)
        if not path.is_file():
            return pd.DataFrame(columns=list(SENTIMENT_LABELS_COLUMNS))
        df = pd.read_parquet(path)
        for col in SENTIMENT_LABELS_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df

    def load_crawled_history_items(
        self,
        history_path: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Read deduplicated pulled records strictly from crawl4ai_items_history.parquet."""
        target = history_path or self.config.crawler.history_parquet_path
        if not target:
            raise ValueError(
                "crawler.history_parquet_path must be configured so NewsThreadsAnalyzer "
                "can read crawl4ai_items_history.parquet."
            )
        path = Path(target)
        if not path.is_file():
            return []

        df = pd.read_parquet(path)
        if df.empty:
            return []

        s_date = start_date if start_date is not None else self.config.start_date
        e_date = end_date if end_date is not None else self.config.end_date
        if "first_seen_date" in df.columns:
            dates = df["first_seen_date"].fillna("").astype(str).str.strip()
            if s_date:
                df = df[dates >= str(s_date)]
                dates = df["first_seen_date"].fillna("").astype(str).str.strip()
            if e_date:
                df = df[dates <= str(e_date)]

        records: List[Dict[str, Any]] = []
        for row in df.where(pd.notna(df), None).to_dict(orient="records"):
            rec = dict(row)
            rec["Date"] = rec.get("first_seen_date") or rec.get("Date")
            if not rec.get("pull_method"):
                rec["pull_method"] = "url"
            rec["success"] = True
            kw_raw = rec.get("matched_keywords")
            if isinstance(kw_raw, str):
                rec["matched_keywords"] = [x.strip() for x in kw_raw.split(",") if x.strip()]
            elif kw_raw is None:
                rec["matched_keywords"] = []
            records.append(rec)
        return records

    def fetch_news_and_threads(self, save_outputs: bool = False) -> Dict[str, Any]:
        """
        Invoke Crawl4AINewsThreadsCrawler to pull & deduplicate into crawl4ai_items_history.parquet,
        then consume records strictly from crawl4ai_items_history.parquet.
        """
        crawler_cfg = self._resolved_crawler_config()
        if not crawler_cfg.history_parquet_path:
            raise ValueError(
                "crawler.history_parquet_path must be configured (crawl4ai_items_history.parquet "
                "is the sole data interface between the crawler tool and analyzer module)."
            )

        crawl_res: Dict[str, Any] = {}
        if crawler_cfg.enabled:
            kwargs: Dict[str, Any] = {}
            if self._crawler_factory is not None:
                kwargs["crawler_factory"] = self._crawler_factory
            if self._http_get is not None:
                kwargs["http_get"] = self._http_get
            crawler = self._crawler_cls(crawler_cfg, **kwargs)
            crawl_res = crawler.run(save_outputs=save_outputs)

        records = self.load_crawled_history_items(
            history_path=crawler_cfg.history_parquet_path,
            start_date=crawler_cfg.start_date,
            end_date=crawler_cfg.end_date,
        )
        return {
            "records": records,
            "total_records": len(records),
            "new_records_pulled": len(crawl_res.get("new_records") or crawl_res.get("records") or []),
            "skipped_duplicates": int(crawl_res.get("skipped_duplicates", 0)),
            "history_parquet_path": crawler_cfg.history_parquet_path,
            "archive_paths": list(crawl_res.get("archive_paths") or []),
            "output_json_path": crawl_res.get("output_json_path"),
            "output_csv_path": crawl_res.get("output_csv_path"),
        }

    def _get_hf_pipeline(self, model_cfg: SentimentModelConfig) -> Any:
        if model_cfg.model_name in self._hf_pipeline_cache:
            return self._hf_pipeline_cache[model_cfg.model_name]
        if self._hf_pipeline_factory is not None:
            pipe = self._hf_pipeline_factory(model_cfg)
        else:
            from transformers import pipeline

            try:
                pipe = pipeline(
                    "sentiment-analysis",
                    model=model_cfg.model_name,
                    truncation=True,
                    max_length=512,
                )
            except ValueError as exc:
                if "model_type" not in str(exc):
                    raise
                from transformers import (
                    BertConfig,
                    BertForSequenceClassification,
                    BertTokenizerFast,
                )

                cfg = BertConfig.from_pretrained(model_cfg.model_name)
                mdl = BertForSequenceClassification.from_pretrained(
                    model_cfg.model_name, config=cfg
                )
                tok = BertTokenizerFast.from_pretrained(model_cfg.model_name)
                pipe = pipeline(
                    "sentiment-analysis",
                    model=mdl,
                    tokenizer=tok,
                    truncation=True,
                    max_length=512,
                )
        self._hf_pipeline_cache[model_cfg.model_name] = pipe
        return pipe

    def _score_with_huggingface(
        self,
        model_cfg: SentimentModelConfig,
        texts: List[str],
    ) -> List[Optional[int]]:
        if not texts:
            return []
        try:
            pipe = self._get_hf_pipeline(model_cfg)
        except Exception as exc:
            self._run_events.append(
                f"[WARN] HF model {model_cfg.name} ({model_cfg.model_name}) load failed: {exc}"
            )
            return [None] * len(texts)

        labels: List[Optional[int]] = []
        bs = max(1, int(model_cfg.batch_size))
        for start in range(0, len(texts), bs):
            batch = [t[: model_cfg.max_chars] for t in texts[start : start + bs]]
            try:
                outputs = pipe(batch)
                for out in outputs:
                    raw_lbl = out.get("label") if isinstance(out, dict) else out
                    labels.append(normalize_sentiment_label(raw_lbl))
            except Exception as exc:
                self._run_events.append(
                    f"[WARN] HF model {model_cfg.name} ({model_cfg.model_name}) batch failed: {exc}"
                )
                labels.extend([None] * len(batch))
        return labels

    def _score_with_gemini(
        self,
        model_cfg: SentimentModelConfig,
        texts: List[str],
    ) -> List[Optional[int]]:
        if not texts:
            return []
        api_key = _resolve_gemini_api_key(model_cfg)
        if not api_key:
            self._run_events.append(
                f"[WARN] Gemini model {model_cfg.name} skipped: no api_key or env var "
                f"{model_cfg.api_key_env!r} configured."
            )
            return [None] * len(texts)

        if self._gemini_client_factory is not None:
            client = self._gemini_client_factory(api_key)
        else:
            from google import genai

            client = genai.Client(api_key=api_key)

        try:
            from google.genai import types as genai_types

            gen_cfg = genai_types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                system_instruction=(
                    "You are a financial market sentiment classifier. "
                    "Classify each item strictly from a market/investor perspective as "
                    "1 (Positive/Bullish), -1 (Negative/Bearish), or 0 (Neutral/Mixed). "
                    "Return ONLY a JSON array of objects: [{\"id\": int, \"sentiment\": -1|0|1}]."
                ),
            )
        except Exception:
            gen_cfg = None

        labels: List[Optional[int]] = []
        bs = max(1, int(model_cfg.batch_size))
        max_retries = max(0, int(model_cfg.max_retries))
        base_backoff = max(0.0, float(model_cfg.retry_backoff_sec))

        def _is_transient(exc: Exception) -> bool:
            msg = str(exc).lower()
            return any(
                tok in msg
                for tok in ("503", "429", "unavailable", "resource_exhausted", "rate", "timeout", "timed out", "connection")
            )

        for start in range(0, len(texts), bs):
            batch = [t[: model_cfg.max_chars] for t in texts[start : start + bs]]
            payload = [{"id": idx, "text": txt} for idx, txt in enumerate(batch)]
            prompt = (
                "Classify the investor/market sentiment for each item below. "
                "Return JSON array [{\"id\": <id>, \"sentiment\": <1|0|-1>}]:\n"
                + json.dumps(payload, ensure_ascii=False)
            )
            call_kwargs: Dict[str, Any] = {
                "model": model_cfg.model_name,
                "contents": prompt,
            }
            if gen_cfg is not None:
                call_kwargs["config"] = gen_cfg

            batch_labels: Optional[List[Optional[int]]] = None
            last_exc: Optional[Exception] = None
            for attempt in range(max_retries + 1):
                try:
                    resp = client.models.generate_content(**call_kwargs)
                    resp_text = getattr(resp, "text", None) or ""
                    batch_labels = _parse_gemini_batch_json(resp_text, len(batch))
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries and _is_transient(exc):
                        delay = base_backoff * (2 ** attempt)
                        if delay > 0:
                            self._sleep(delay)
                        continue
                    break

            if batch_labels is not None:
                labels.extend(batch_labels)
            else:
                self._run_events.append(
                    f"[WARN] Gemini model {model_cfg.name} ({model_cfg.model_name}) batch failed: {last_exc}"
                )
                labels.extend([None] * len(batch))
        return labels

    def _score_batch_for_model(
        self,
        model_cfg: SentimentModelConfig,
        texts: List[str],
    ) -> List[Optional[int]]:
        if model_cfg.name in self._custom_scorers:
            return self._custom_scorers[model_cfg.name](model_cfg, texts)
        if model_cfg.backend == "huggingface":
            return self._score_with_huggingface(model_cfg, texts)
        if model_cfg.backend == "gemini":
            return self._score_with_gemini(model_cfg, texts)
        raise ValueError(f"Unsupported sentiment model backend: {model_cfg.backend!r}")

    def score_records(
        self,
        records: List[Dict[str, Any]],
        labels_path: Optional[str] = None,
        persist_labels: bool = True,
    ) -> Dict[str, Any]:
        """
        Score records using each enabled model in config.models, caching per-article
        sentiment labels strictly in the analyzer's own sentiment_labels_path Parquet file.
        """
        scored_records = [dict(r) for r in records]
        enabled_models = [m for m in self.config.models.values() if m.enabled]
        if not scored_records or not enabled_models:
            return {"records": scored_records, "model_stats": {}}

        target_labels = labels_path or self.config.sentiment_labels_path
        labels_df = self.load_sentiment_labels(target_labels) if target_labels else pd.DataFrame()
        cache_by_hash: Dict[str, Dict[str, Any]] = {}
        if not labels_df.empty and "item_hash" in labels_df.columns:
            for row in labels_df.to_dict(orient="records"):
                h = row.get("item_hash")
                if h:
                    cache_by_hash[str(h)] = row

        # Ensure every record has an item_hash for label cache lookup/update
        rec_by_hash: Dict[str, Dict[str, Any]] = {}
        for rec in scored_records:
            if not rec.get("item_hash"):
                txt = build_item_text(rec) or str(rec.get("url") or "")
                rec["item_hash"] = compute_item_hash(str(rec.get("source") or ""), txt)
            rec_by_hash[str(rec["item_hash"])] = rec

        model_stats: Dict[str, Dict[str, int]] = {}
        label_updates: Dict[str, Dict[str, Any]] = {}

        for model_cfg in enabled_models:
            col = model_label_column(model_cfg.name)
            to_score_indices: List[int] = []
            to_score_texts: List[str] = []
            cached_count = 0

            for idx, rec in enumerate(scored_records):
                if rec.get("success") is False:
                    rec[col] = None
                    continue
                existing_val = normalize_sentiment_label(rec.get(col))
                if existing_val is None:
                    cached_row = cache_by_hash.get(str(rec["item_hash"]))
                    if cached_row is not None:
                        existing_val = normalize_sentiment_label(cached_row.get(col))
                if existing_val is not None:
                    rec[col] = existing_val
                    cached_count += 1
                else:
                    txt = build_item_text(rec)
                    if not txt:
                        rec[col] = None
                    else:
                        to_score_indices.append(idx)
                        to_score_texts.append(txt)

            newly_scored = 0
            failed_count = 0
            if to_score_texts:
                predicted = self._score_batch_for_model(model_cfg, to_score_texts)
                for rec_idx, lbl in zip(to_score_indices, predicted):
                    scored_records[rec_idx][col] = lbl
                    if lbl is not None:
                        newly_scored += 1
                        h = str(scored_records[rec_idx]["item_hash"])
                        label_updates.setdefault(h, {})[col] = lbl
                    else:
                        failed_count += 1

            pos = sum(1 for r in scored_records if r.get(col) == 1)
            neg = sum(1 for r in scored_records if r.get(col) == -1)
            neu = sum(1 for r in scored_records if r.get(col) == 0)
            model_stats[model_cfg.name] = {
                "newly_scored": newly_scored,
                "cached": cached_count,
                "failed": failed_count,
                "positive": pos,
                "neutral": neu,
                "negative": neg,
            }

        if persist_labels and target_labels and label_updates:
            now_ts = dt.datetime.now(dt.timezone.utc).isoformat()
            if labels_df.empty:
                labels_df = pd.DataFrame(columns=list(SENTIMENT_LABELS_COLUMNS))
            for col_updates in label_updates.values():
                for col_name in col_updates:
                    if col_name not in labels_df.columns:
                        labels_df[col_name] = pd.Series(dtype="float64")

            hash_to_idx = {
                str(val): idx
                for idx, val in labels_df["item_hash"].items()
                if pd.notna(val)
            }
            new_rows: List[Dict[str, Any]] = []
            for item_hash, col_updates in label_updates.items():
                row_idx = hash_to_idx.get(item_hash)
                if row_idx is not None:
                    for col_name, lbl in col_updates.items():
                        labels_df.at[row_idx, col_name] = float(lbl)
                    labels_df.at[row_idx, "scored_at"] = now_ts
                else:
                    src_rec = rec_by_hash.get(item_hash, {})
                    new_row: Dict[str, Any] = {
                        "item_hash": item_hash,
                        "source": src_rec.get("source"),
                        "pull_method": src_rec.get("pull_method") or "url",
                        "first_seen_date": src_rec.get("first_seen_date") or src_rec.get("Date"),
                        "scored_at": now_ts,
                    }
                    for col_name, lbl in col_updates.items():
                        new_row[col_name] = float(lbl)
                    new_rows.append(new_row)

            if new_rows:
                add_df = pd.DataFrame(new_rows)
                labels_df = pd.concat([labels_df, add_df], ignore_index=True)

            out_path = Path(target_labels)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            labels_df.to_parquet(out_path, index=False)

        return {"records": scored_records, "model_stats": model_stats}

    def compute_nssi_tables(
        self,
        records: List[Dict[str, Any]],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute per-source daily NSSI and aggregate daily NSSI:
        - url_nssi: source-weighted NSSI across active pull_method='url' sources
        - keyword_nssi: pure pooled net share across pull_method='keyword' items
        - combined_nssi: record-count-weighted average of url_nssi and keyword_nssi
        """
        enabled_models = [m for m in self.config.models.values() if m.enabled]
        if not records or not enabled_models:
            return (
                pd.DataFrame(columns=list(DAILY_NSSI_COLUMNS)),
                pd.DataFrame(columns=list(PER_SOURCE_NSSI_COLUMNS)),
            )

        all_configured = [*self.config.crawler.sources, *self.config.crawler.search_engines]
        source_weights: Dict[str, float] = {
            s.name: float(s.weight) for s in all_configured
        }
        source_kinds: Dict[str, str] = {
            s.name: s.kind for s in all_configured
        }

        per_source_rows: List[Dict[str, Any]] = []
        daily_rows: List[Dict[str, Any]] = []

        for model_cfg in enabled_models:
            col = model_label_column(model_cfg.name)
            scored_items: List[Dict[str, Any]] = []
            for rec in records:
                if rec.get("success") is False:
                    continue
                date_val = str(rec.get("Date") or "").strip()
                if not date_val:
                    continue
                lbl = normalize_sentiment_label(rec.get(col))
                if lbl is None:
                    continue
                src_name = str(rec.get("source") or "unknown").strip()
                pull_method = str(rec.get("pull_method") or "url").strip().lower()
                if pull_method not in {"url", "keyword"}:
                    pull_method = "url"
                kind = str(rec.get("kind") or source_kinds.get(src_name) or "news").strip().lower()
                w_i = (
                    compute_thread_weight(rec.get("upvotes"), rec.get("comment_count"))
                    if kind == "thread"
                    else 1.0
                )
                scored_items.append(
                    {
                        "Date": date_val,
                        "source": src_name,
                        "pull_method": pull_method,
                        "kind": kind,
                        "label": int(lbl),
                        "weight": w_i,
                    }
                )

            if not scored_items:
                continue

            items_df = pd.DataFrame(scored_items)

            # 1. Per-(Date, source, pull_method) NSSI
            active_url_src_by_date: Dict[str, List[Tuple[float, float]]] = {}
            for (date_val, src_name, pull_method), grp in items_df.groupby(
                ["Date", "source", "pull_method"], sort=True
            ):
                kind = str(grp["kind"].iloc[0])
                item_count = int(len(grp))
                pos_count = int((grp["label"] == 1).sum())
                neg_count = int((grp["label"] == -1).sum())
                neu_count = int((grp["label"] == 0).sum())
                if kind == "thread":
                    weight_sum = float(grp["weight"].sum())
                    weighted_signed = float((grp["label"] * grp["weight"]).sum())
                    src_nssi = weighted_signed / weight_sum if weight_sum > 0 else 0.0
                else:
                    weight_sum = float(item_count)
                    src_nssi = float(pos_count - neg_count) / float(item_count) if item_count > 0 else 0.0

                alpha = float(source_weights.get(src_name, 1.0)) if pull_method == "url" else 1.0
                per_source_rows.append(
                    {
                        "Date": date_val,
                        "model": model_cfg.name,
                        "source": src_name,
                        "pull_method": pull_method,
                        "kind": kind,
                        "source_weight": alpha,
                        "item_count": item_count,
                        "pos_count": pos_count,
                        "neg_count": neg_count,
                        "neu_count": neu_count,
                        "weight_sum": weight_sum,
                        "nssi": src_nssi,
                    }
                )
                if pull_method == "url" and alpha > 0.0:
                    active_url_src_by_date.setdefault(date_val, []).append((alpha, src_nssi))

            # 2. Daily URL NSSI, Keyword NSSI (pooled), and Record-Weighted Combined NSSI
            for date_val, grp in items_df.groupby("Date", sort=True):
                url_grp = grp[grp["pull_method"] == "url"]
                kw_grp = grp[grp["pull_method"] == "keyword"]

                news_grp = url_grp[url_grp["kind"] == "news"]
                threads_grp = url_grp[url_grp["kind"] == "thread"]

                news_count = int(len(news_grp))
                if news_count > 0:
                    n_pos = int((news_grp["label"] == 1).sum())
                    n_neg = int((news_grp["label"] == -1).sum())
                    news_nssi: Optional[float] = float(n_pos - n_neg) / float(news_count)
                else:
                    news_nssi = None

                threads_count = int(len(threads_grp))
                if threads_count > 0:
                    t_w_sum = float(threads_grp["weight"].sum())
                    t_signed = float((threads_grp["label"] * threads_grp["weight"]).sum())
                    threads_nssi: Optional[float] = (t_signed / t_w_sum) if t_w_sum > 0 else None
                else:
                    threads_nssi = None

                url_count = int(len(url_grp))
                src_pairs = active_url_src_by_date.get(date_val, [])
                total_src_weight = sum(alpha for alpha, _ in src_pairs)
                if url_count > 0 and total_src_weight > 0.0:
                    url_nssi: Optional[float] = (
                        sum(alpha * nssi_val for alpha, nssi_val in src_pairs) / total_src_weight
                    )
                else:
                    url_nssi = None

                kw_count = int(len(kw_grp))
                if kw_count > 0:
                    kw_pos = int((kw_grp["label"] == 1).sum())
                    kw_neg = int((kw_grp["label"] == -1).sum())
                    keyword_nssi: Optional[float] = float(kw_pos - kw_neg) / float(kw_count)
                else:
                    keyword_nssi = None

                if url_count > 0 and kw_count > 0 and url_nssi is not None and keyword_nssi is not None:
                    combined_nssi: Optional[float] = (
                        url_count * url_nssi + kw_count * keyword_nssi
                    ) / float(url_count + kw_count)
                elif url_count > 0 and url_nssi is not None:
                    combined_nssi = url_nssi
                elif kw_count > 0 and keyword_nssi is not None:
                    combined_nssi = keyword_nssi
                else:
                    combined_nssi = None

                daily_rows.append(
                    {
                        "Date": date_val,
                        "model": model_cfg.name,
                        "news_nssi": news_nssi,
                        "threads_nssi": threads_nssi,
                        "url_nssi": url_nssi,
                        "keyword_nssi": keyword_nssi,
                        "combined_nssi": combined_nssi,
                        "news_count": news_count,
                        "threads_count": threads_count,
                        "url_count": url_count,
                        "keyword_count": kw_count,
                        "total_count": int(len(grp)),
                        "active_sources": int(grp["source"].nunique()),
                        "total_source_weight": float(total_src_weight),
                    }
                )

        daily_df = (
            pd.DataFrame(daily_rows, columns=list(DAILY_NSSI_COLUMNS))
            .sort_values(["Date", "model"])
            .reset_index(drop=True)
            if daily_rows
            else pd.DataFrame(columns=list(DAILY_NSSI_COLUMNS))
        )
        per_source_df = (
            pd.DataFrame(per_source_rows, columns=list(PER_SOURCE_NSSI_COLUMNS))
            .sort_values(["Date", "model", "source", "pull_method"])
            .reset_index(drop=True)
            if per_source_rows
            else pd.DataFrame(columns=list(PER_SOURCE_NSSI_COLUMNS))
        )
        return daily_df, per_source_df

    def write_run_log(
        self,
        *,
        action: str,
        summary: Dict[str, Any],
        log_path: Optional[str] = None,
    ) -> Optional[Path]:
        """Append a structured run summary entry to the configured log file."""
        target = log_path or self.config.log_path
        if not target:
            return None
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "action": action,
            "start_date": self.config.start_date,
            "end_date": self.config.end_date,
            **summary,
            "events": list(self._run_events),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def _merge_and_write_csv(
        new_df: Optional[pd.DataFrame],
        out_path: Optional[str],
        dedup_cols: Sequence[str],
        sort_cols: Sequence[str],
        existing_path: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[str]]:
        if not out_path:
            return (new_df.copy() if new_df is not None else pd.DataFrame()), None

        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        frames: List[pd.DataFrame] = []
        if existing_path and Path(existing_path).is_file():
            old_df = pd.read_csv(existing_path)
            if not old_df.empty:
                frames.append(old_df)
        if new_df is not None and not new_df.empty:
            frames.append(new_df.copy())

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            valid_dedup = [c for c in dedup_cols if c in combined.columns]
            if valid_dedup:
                combined = combined.drop_duplicates(subset=valid_dedup, keep="last")
            valid_sort = [c for c in sort_cols if c in combined.columns]
            if valid_sort:
                combined = combined.sort_values(valid_sort)
            combined = combined.reset_index(drop=True)
        else:
            combined = new_df.copy() if new_df is not None else pd.DataFrame()

        combined.to_csv(target, index=False)
        return combined, str(target)

    def merge_and_save(
        self,
        *,
        total_records: int = 0,
        new_records_pulled: int = 0,
        daily_nssi_df: Optional[pd.DataFrame] = None,
        per_source_nssi_df: Optional[pd.DataFrame] = None,
        plan_action: str = "fresh",
        save_daily: bool = True,
        save_per_source: bool = True,
        model_stats: Optional[Dict[str, Any]] = None,
        skipped_duplicates: int = 0,
        history_parquet_path: Optional[str] = None,
        archive_paths: Optional[List[str]] = None,
        output_json_path: Optional[str] = None,
        output_csv_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merge NSSI tables with configured existing CSVs (without overwriting) and write analyzer run log."""
        if save_daily:
            merged_daily_nssi, saved_nssi_path = self._merge_and_write_csv(
                daily_nssi_df,
                self.config.nssi_output_path,
                dedup_cols=("Date", "model"),
                sort_cols=("Date", "model"),
                existing_path=self.config.previous_output_path,
            )
        else:
            saved_nssi_path = self.config.nssi_output_path
            merged_daily_nssi = (
                pd.read_csv(self.config.previous_output_path)
                if self.config.previous_output_path and Path(self.config.previous_output_path).is_file()
                else pd.DataFrame()
            )

        if save_per_source:
            merged_per_src_nssi, saved_per_src_path = self._merge_and_write_csv(
                per_source_nssi_df,
                self.config.per_source_nssi_output_path,
                dedup_cols=("Date", "model", "source", "pull_method"),
                sort_cols=("Date", "model", "source", "pull_method"),
                existing_path=self.config.per_source_previous_output_path,
            )
        else:
            saved_per_src_path = self.config.per_source_nssi_output_path
            merged_per_src_nssi = (
                pd.read_csv(self.config.per_source_previous_output_path)
                if self.config.per_source_previous_output_path
                and Path(self.config.per_source_previous_output_path).is_file()
                else pd.DataFrame()
            )

        saved_log_path = self.write_run_log(
            action=plan_action,
            summary={
                "total_records": int(total_records),
                "new_records_pulled": int(new_records_pulled),
                "skipped_duplicates": int(skipped_duplicates),
                "daily_nssi_rows": len(merged_daily_nssi),
                "per_source_nssi_rows": len(merged_per_src_nssi),
                "model_stats": model_stats or {},
                "history_parquet_path": history_parquet_path,
                "sentiment_labels_path": self.config.sentiment_labels_path,
                "archive_paths": list(archive_paths or []),
                "nssi_output_path": saved_nssi_path,
                "per_source_nssi_output_path": saved_per_src_path,
                "crawler_output_json_path": output_json_path,
                "crawler_output_csv_path": output_csv_path,
            },
        )

        return {
            "daily_nssi": merged_daily_nssi,
            "per_source_nssi": merged_per_src_nssi,
            "total_records": int(total_records),
            "archive_paths": list(archive_paths or []),
            "nssi_output_path": saved_nssi_path,
            "per_source_nssi_output_path": saved_per_src_path,
            "sentiment_labels_path": self.config.sentiment_labels_path,
            "history_parquet_path": history_parquet_path,
            "output_json_path": output_json_path,
            "output_csv_path": output_csv_path,
            "log_path": str(saved_log_path) if saved_log_path else None,
        }

    def analyze_once(self) -> Dict[str, Any]:
        """
        Invoke crawler to update crawl4ai_items_history.parquet, read deduplicated items
        strictly from crawl4ai_items_history.parquet, score sentiment into separate
        labels parquet, and compute daily/per-source NSSI tables.
        """
        self._run_events = []
        crawl_result = self.fetch_news_and_threads(save_outputs=True)
        raw_records = list(crawl_result.get("records") or [])
        scored = self.score_records(
            raw_records,
            labels_path=self.config.sentiment_labels_path,
            persist_labels=bool(self.config.sentiment_labels_path),
        )
        records = scored["records"]
        model_stats = scored["model_stats"]

        daily_nssi_df, per_source_nssi_df = self.compute_nssi_tables(records)
        return {
            "records": records,
            "daily_nssi": daily_nssi_df,
            "per_source_nssi": per_source_nssi_df,
            "total_records": len(records),
            "new_records_pulled": crawl_result.get("new_records_pulled", 0),
            "skipped_duplicates": crawl_result.get("skipped_duplicates", 0),
            "history_parquet_path": crawl_result.get("history_parquet_path"),
            "sentiment_labels_path": self.config.sentiment_labels_path,
            "archive_paths": crawl_result.get("archive_paths", []),
            "model_stats": model_stats,
            "events": list(self._run_events),
            "output_json_path": crawl_result.get("output_json_path"),
            "output_csv_path": crawl_result.get("output_csv_path"),
        }

    def run(self, save_outputs: bool = True) -> Dict[str, Any]:
        """Inspect previous NSSI outputs, pull/score needed items, merge without overwriting, and save."""
        if not save_outputs:
            return self.analyze_once()

        exists, latest = inspect_previous_output(self.config.previous_output_path, date_col="Date")
        nssi_plan = resolve_update_window(
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            file_exists=exists,
            latest_existing_date=latest,
        )
        per_src_plan = None
        if self.config.per_source_nssi_output_path and self.config.per_source_previous_output_path:
            ps_exists, ps_latest = inspect_previous_output(
                self.config.per_source_previous_output_path, date_col="Date"
            )
            per_src_plan = resolve_update_window(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                file_exists=ps_exists,
                latest_existing_date=ps_latest,
            )

        active_plans = [nssi_plan] + ([per_src_plan] if per_src_plan is not None else [])
        needed_plans = [p for p in active_plans if p.action != "skip"]
        print(f"[news_threads_analyzer] Plan={nssi_plan.action} | {nssi_plan.reason}")

        if not needed_plans:
            if self.config.log_path:
                self.write_run_log(action="skip", summary={"reason": nssi_plan.reason})
            return {"status": "skipped", "plan": nssi_plan, "per_source_plan": per_src_plan}

        orig_start, orig_end = self.config.start_date, self.config.end_date
        orig_c_start, orig_c_end = self.config.crawler.start_date, self.config.crawler.end_date
        fetch_starts = [p.fetch_start for p in needed_plans if p.fetch_start is not None]
        fetch_ends = [p.fetch_end for p in needed_plans if p.fetch_end is not None]
        eff_start = min(fetch_starts).strftime("%Y-%m-%d") if fetch_starts else orig_start
        eff_end = max(fetch_ends).strftime("%Y-%m-%d") if fetch_ends else orig_end
        self.config.start_date = eff_start
        self.config.end_date = eff_end
        self.config.crawler.start_date = eff_start
        self.config.crawler.end_date = eff_end
        try:
            results = self.analyze_once()
        finally:
            self.config.start_date, self.config.end_date = orig_start, orig_end
            self.config.crawler.start_date, self.config.crawler.end_date = orig_c_start, orig_c_end

        overall_action = (
            "incremental" if any(p.action == "incremental" for p in needed_plans) else "fresh"
        )
        analyzed_records = list(results.get("records") or [])
        merged = self.merge_and_save(
            total_records=int(results.get("total_records", len(analyzed_records))),
            new_records_pulled=int(results.get("new_records_pulled", 0)),
            daily_nssi_df=results.get("daily_nssi"),
            per_source_nssi_df=results.get("per_source_nssi"),
            plan_action=overall_action,
            save_daily=(nssi_plan.action != "skip"),
            save_per_source=(per_src_plan.action != "skip" if per_src_plan is not None else True),
            model_stats=results.get("model_stats"),
            skipped_duplicates=int(results.get("skipped_duplicates", 0)),
            history_parquet_path=results.get("history_parquet_path"),
            archive_paths=results.get("archive_paths"),
            output_json_path=results.get("output_json_path"),
            output_csv_path=results.get("output_csv_path"),
        )
        daily_nssi_df = merged.get("daily_nssi")
        nssi_rows = len(daily_nssi_df) if daily_nssi_df is not None else 0
        print(
            f"[news_threads_analyzer] Analyzed {merged.get('total_records', 0)} records, "
            f"{nssi_rows} NSSI rows (pulled={results.get('new_records_pulled', 0)}, "
            f"nssi={merged.get('nssi_output_path')}, labels={merged.get('sentiment_labels_path')}, "
            f"log={merged.get('log_path')})."
        )
        return {
            "status": overall_action,
            "plan": nssi_plan,
            "per_source_plan": per_src_plan,
            "records": analyzed_records,
            "total_records": merged.get("total_records", 0),
            "new_records": int(results.get("new_records_pulled", 0)),
            "new_records_pulled": int(results.get("new_records_pulled", 0)),
            "skipped_duplicates": int(results.get("skipped_duplicates", 0)),
            "rows": merged.get("total_records", 0),
            "nssi_rows": nssi_rows,
            "daily_nssi": merged.get("daily_nssi"),
            "per_source_nssi": merged.get("per_source_nssi"),
            "model_stats": results.get("model_stats"),
            "archive_paths": merged.get("archive_paths", []),
            "nssi_output_path": merged.get("nssi_output_path"),
            "per_source_nssi_output_path": merged.get("per_source_nssi_output_path"),
            "sentiment_labels_path": merged.get("sentiment_labels_path"),
            "history_parquet_path": merged.get("history_parquet_path"),
            "log_path": merged.get("log_path"),
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NewsThreadsAnalyzer from a JSON config.")
    parser.add_argument(
        "--config",
        default="pipeline_config.sample.json",
        help="Path to the JSON pipeline configuration file.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write NSSI CSV outputs or run log to disk.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    from config_parser import parse_pipeline_config, to_news_threads_analyzer_config

    args = _parse_args()
    pipeline_cfg = parse_pipeline_config(args.config)
    analyzer_cfg = to_news_threads_analyzer_config(pipeline_cfg.news_threads_analyzer)
    result = NewsThreadsAnalyzer(analyzer_cfg).run(save_outputs=not args.no_save)
    print(f"[news_threads_analyzer] status={result.get('status')}, total_records={result.get('total_records', 0)}")
