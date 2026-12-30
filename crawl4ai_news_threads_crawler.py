from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, parse_qsl, quote_plus, urlencode, urljoin, urlsplit, urlunsplit

import pandas as pd

try:
    import feedparser
except ImportError:  # pragma: no cover
    feedparser = None

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
    from crawl4ai.extraction_strategy import JsonCssExtractionStrategy
except ImportError:  # pragma: no cover - optional at import time for environments without crawl4ai
    AsyncWebCrawler = None
    BrowserConfig = None
    CacheMode = None
    CrawlerRunConfig = None
    JsonCssExtractionStrategy = None


VALID_SOURCE_KINDS = {"news", "thread"}
VALID_FETCH_MODES = {"html", "rss"}
VALID_PULL_METHODS = {"url", "keyword"}

RECORD_COLUMNS: Tuple[str, ...] = (
    "Date",
    "published_at",
    "source",
    "pull_method",
    "kind",
    "record_type",
    "url",
    "seed_url",
    "title",
    "author",
    "thread_id",
    "comment_id",
    "parent_id",
    "reply_depth",
    "score",
    "upvotes",
    "comment_count",
    "section_tag",
    "snippet",
    "content",
    "matched_keywords",
    "success",
    "error",
    "crawled_at",
)

HISTORY_PARQUET_COLUMNS: Tuple[str, ...] = (
    "item_hash",
    "source",
    "pull_method",
    "kind",
    "record_type",
    "first_seen_date",
    "url",
    "title",
    "author",
    "thread_id",
    "comment_id",
    "parent_id",
    "reply_depth",
    "score",
    "upvotes",
    "comment_count",
    "section_tag",
    "snippet",
    "content",
    "matched_keywords",
    "crawled_at",
)


@dataclass
class Crawl4AISourceChannelConfig:
    """Optional channel override inside a combined parent Crawl4AISourceConfig."""

    name: Optional[str] = None
    fetch_mode: str = "html"
    urls: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    search_url_templates: List[str] = field(default_factory=list)
    enabled: bool = True
    css_schema: Optional[Dict[str, Any]] = None
    css_selector: Optional[str] = None
    follow_links: bool = False
    link_url_pattern: Optional[str] = None
    max_links: Optional[int] = None
    filter_by_keywords: Optional[bool] = None
    headlines_only: Optional[bool] = None
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        self.fetch_mode = str(self.fetch_mode).strip().lower()
        if self.fetch_mode not in VALID_FETCH_MODES:
            raise ValueError(
                f"Invalid channel fetch_mode {self.fetch_mode!r}. "
                f"Expected one of {sorted(VALID_FETCH_MODES)}."
            )
        if self.max_links is not None:
            self.max_links = int(self.max_links)
            if self.max_links < 0:
                raise ValueError(f"channel max_links must be >= 0, got {self.max_links}.")


@dataclass
class Crawl4AISourceConfig:
    """Configuration for a single news or discussion-thread crawl source."""

    name: str
    kind: str = "news"
    short_name: Optional[str] = None
    fetch_mode: str = "html"
    weight: float = 1.0
    urls: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    search_url_templates: List[str] = field(default_factory=list)
    enabled: bool = True
    css_schema: Optional[Dict[str, Any]] = None
    css_selector: Optional[str] = None
    follow_links: bool = False
    link_url_pattern: Optional[str] = None
    max_links: int = 10
    filter_by_keywords: Optional[bool] = None
    headlines_only: bool = False
    notes: Optional[str] = None
    pull_method: str = "url"
    channels: List[Crawl4AISourceChannelConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.kind = str(self.kind).strip().lower()
        if self.kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid source kind {self.kind!r} for source {self.name!r}. "
                f"Expected one of {sorted(VALID_SOURCE_KINDS)}."
            )
        self.fetch_mode = str(self.fetch_mode).strip().lower()
        if self.fetch_mode not in VALID_FETCH_MODES:
            raise ValueError(
                f"Invalid fetch_mode {self.fetch_mode!r} for source {self.name!r}. "
                f"Expected one of {sorted(VALID_FETCH_MODES)}."
            )
        self.pull_method = str(self.pull_method).strip().lower()
        if self.pull_method not in VALID_PULL_METHODS:
            raise ValueError(
                f"Invalid pull_method {self.pull_method!r} for source {self.name!r}. "
                f"Expected one of {sorted(VALID_PULL_METHODS)}."
            )
        self.weight = float(self.weight)
        if self.weight < 0.0:
            raise ValueError(f"weight must be >= 0 for source {self.name!r}, got {self.weight}.")
        if not self.short_name:
            self.short_name = re.sub(r"[^a-zA-Z0-9]+", "_", self.name.lower()).strip("_") or "src"
        if self.max_links < 0:
            raise ValueError(f"max_links must be >= 0 for source {self.name!r}, got {self.max_links}.")

        normalized_channels: List[Crawl4AISourceChannelConfig] = []
        for ch in self.channels:
            if isinstance(ch, Crawl4AISourceChannelConfig):
                normalized_channels.append(ch)
            elif isinstance(ch, dict):
                normalized_channels.append(Crawl4AISourceChannelConfig(**ch))
            else:
                raise ValueError(
                    f"Invalid channel entry in source {self.name!r}: expected Crawl4AISourceChannelConfig or dict."
                )
        self.channels = normalized_channels

    def expand_channels(self) -> List["Crawl4AISourceConfig"]:
        """Expand combined parent channels into runnable source specs retaining parent name & weight."""
        if not self.enabled:
            return []
        if not self.channels:
            return [self]
        expanded: List[Crawl4AISourceConfig] = []
        for ch in self.channels:
            if not ch.enabled:
                continue
            expanded.append(
                Crawl4AISourceConfig(
                    name=self.name,
                    kind=self.kind,
                    short_name=self.short_name,
                    fetch_mode=ch.fetch_mode,
                    weight=self.weight,
                    urls=list(ch.urls),
                    keywords=_dedupe_preserve_order([*self.keywords, *ch.keywords]),
                    search_url_templates=list(ch.search_url_templates or self.search_url_templates),
                    enabled=True,
                    css_schema=ch.css_schema if ch.css_schema is not None else self.css_schema,
                    css_selector=ch.css_selector if ch.css_selector is not None else self.css_selector,
                    follow_links=ch.follow_links,
                    link_url_pattern=(
                        ch.link_url_pattern
                        if ch.link_url_pattern is not None
                        else self.link_url_pattern
                    ),
                    max_links=ch.max_links if ch.max_links is not None else self.max_links,
                    filter_by_keywords=(
                        ch.filter_by_keywords
                        if ch.filter_by_keywords is not None
                        else self.filter_by_keywords
                    ),
                    headlines_only=(
                        ch.headlines_only if ch.headlines_only is not None else self.headlines_only
                    ),
                    notes=ch.notes or self.notes,
                    pull_method=self.pull_method,
                )
            )
        return expanded


@dataclass
class Crawl4AICrawlerConfig:
    """Configuration for Crawl4AINewsThreadsCrawler (defaults intentionally empty; populate via JSON)."""

    enabled: bool = True
    sources: List[Crawl4AISourceConfig] = field(default_factory=list)
    search_engines: List[Crawl4AISourceConfig] = field(default_factory=list)
    sources_metadata_path: Optional[str] = None
    urls: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    search_url_templates: List[str] = field(default_factory=list)
    default_kind: str = "news"
    crawl_url_sources: bool = True
    keyword_search_enabled: bool = True
    search_engine_overrides: Optional[Dict[str, bool]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    include_live_content: bool = True
    include_snippets: bool = True
    snippet_max_chars: int = 280
    keep_undated_items: bool = True
    filter_by_keywords: bool = False
    headless: bool = True
    enable_stealth: bool = True
    user_agent: Optional[str] = None
    storage_state_path: Optional[str] = None
    use_persistent_context: bool = False
    user_data_dir: Optional[str] = None
    page_timeout_ms: int = 30000
    delay_before_return_html: float = 2.0
    wait_until: str = "domcontentloaded"
    word_count_threshold: int = 10
    bypass_cache: bool = True
    max_concurrent: int = 5
    archive_dir: Optional[str] = None
    archive_filename_template: Optional[str] = None
    use_existing_crawled_data: bool = False
    reuse_existing_only: bool = False
    existing_crawled_dir: Optional[str] = None
    history_parquet_path: Optional[str] = None
    previous_output_json_path: Optional[str] = None
    output_json_path: Optional[str] = None
    previous_output_csv_path: Optional[str] = None
    output_csv_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.default_kind = str(self.default_kind).strip().lower()
        if self.default_kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid default_kind {self.default_kind!r}. Expected one of {sorted(VALID_SOURCE_KINDS)}."
            )
        if self.snippet_max_chars < 1:
            raise ValueError(f"snippet_max_chars must be >= 1, got {self.snippet_max_chars}.")
        if self.page_timeout_ms < 100:
            raise ValueError(f"page_timeout_ms must be >= 100, got {self.page_timeout_ms}.")
        if self.max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {self.max_concurrent}.")
        for eng in self.search_engines:
            eng.pull_method = "keyword"


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for raw in items:
        text = str(raw).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _parse_optional_iso_date(value: Optional[str], field_name: str) -> Optional[dt.date]:
    if value is None or not str(value).strip():
        return None
    try:
        return dt.date.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{field_name} must be YYYY-MM-DD, got {value!r}.") from exc


def _parse_item_timestamp(raw_value: Any) -> Tuple[Optional[str], Optional[dt.date]]:
    """Parse an arbitrary date/timestamp string into (ISO-8601 string, date)."""
    if raw_value is None:
        return None, None
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        # Unix epoch seconds (or milliseconds if large)
        ts_val = float(raw_value)
        if ts_val > 1e12:
            ts_val /= 1000.0
        try:
            parsed_dt = dt.datetime.fromtimestamp(ts_val, tz=dt.timezone.utc)
            return parsed_dt.isoformat(), parsed_dt.date()
        except (OSError, OverflowError, ValueError):
            return None, None

    text = str(raw_value).strip()
    if not text:
        return None, None

    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    if pd.isna(parsed):
        return text, None
    ts = pd.Timestamp(parsed)
    return ts.isoformat(), ts.date()


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _build_snippet(raw_snippet: Any, fallback_content: str, max_chars: int) -> str:
    base = _clean_text(raw_snippet) or _clean_text(fallback_content)
    if not base:
        return ""
    if len(base) <= max_chars:
        return base
    clipped = base[: max(1, max_chars - 3)].rstrip()
    return f"{clipped}..."


def _extract_markdown_text(result: Any) -> str:
    md_obj = getattr(result, "markdown", None)
    if md_obj is None:
        return ""
    if isinstance(md_obj, str):
        return md_obj.strip()
    fit_md = getattr(md_obj, "fit_markdown", None)
    if isinstance(fit_md, str) and fit_md.strip():
        return fit_md.strip()
    raw_md = getattr(md_obj, "raw_markdown", None)
    if isinstance(raw_md, str) and raw_md.strip():
        return raw_md.strip()
    return ""


def _extract_metadata_timestamp(metadata: Dict[str, Any]) -> Tuple[Optional[str], Optional[dt.date]]:
    for key in (
        "article:published_time",
        "og:published_time",
        "published_time",
        "datePublished",
        "pubdate",
        "date",
        "article:modified_time",
    ):
        if metadata.get(key):
            iso_str, parsed_date = _parse_item_timestamp(metadata.get(key))
            if parsed_date is not None:
                return iso_str, parsed_date
    return None, None


def _coerce_score(raw_score: Any) -> Optional[float]:
    if raw_score is None or isinstance(raw_score, bool):
        return None
    if isinstance(raw_score, (int, float)):
        return float(raw_score)
    match = re.search(r"-?\d+(?:\.\d+)?", str(raw_score))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _coerce_nonneg_count(raw_val: Any) -> Optional[float]:
    """Parse an integer/float count from strings like '142 comments' or '1.2k'."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        return max(0.0, float(raw_val))
    text = str(raw_val).strip().lower().replace(",", "")
    if not text:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*([km])?", text)
    if not match:
        return None
    val = float(match.group(1))
    suffix = match.group(2)
    if suffix == "k":
        val *= 1000.0
    elif suffix == "m":
        val *= 1_000_000.0
    return max(0.0, val)


_TRACKING_QUERY_PARAMS = {
    "mod",
    ".tsrc",
    "tsrc",
    "yptr",
    "guccounter",
    "guce_referrer",
    "guce_referrer_sig",
    "fbclid",
    "gclid",
    "ncid",
    "cmpid",
    "rss",
}


def _normalize_text_for_hash(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def compute_item_hash(source: str, text: str) -> str:
    """Compute a deterministic SHA-256 hash of (source, normalized_text)."""
    norm_source = _normalize_text_for_hash(source)
    norm_text = _normalize_text_for_hash(text)
    payload = f"{norm_source}\x1f{norm_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_item_text(record: Dict[str, Any]) -> str:
    """Build canonical item text from crawled text fields for hashing and scoring."""
    parts: List[str] = []
    for key in ("title", "snippet", "content"):
        val = str(record.get(key) or "").strip()
        if val and val not in parts:
            parts.append(val)
    return "\n".join(parts)


def canonicalize_item_url(url: Any) -> str:
    """Normalize a URL by unwrapping redirectors and stripping fragments, tracking params, and trailing slashes."""
    raw = _clean_text(url)
    if not raw or "://" not in raw:
        return raw.lower().rstrip("/") if raw else ""
    parts = urlsplit(raw)
    if parts.netloc.lower().endswith("bing.com") and "apiclick" in parts.path.lower():
        wrapped = parse_qs(parts.query).get("url")
        if wrapped and wrapped[0].startswith(("http://", "https://")):
            return canonicalize_item_url(wrapped[0])
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not (k.lower().startswith("utm_") or k.lower() in _TRACKING_QUERY_PARAMS)
    ]
    clean_path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            clean_path,
            urlencode(clean_query, doseq=True),
            "",
        )
    )


def normalize_title_key(title: Any, strip_publisher_suffix: bool = False) -> str:
    """Collapse whitespace and lowercase an item title (optionally stripping trailing publisher suffix)."""
    cleaned = _clean_text(title)
    if strip_publisher_suffix and cleaned:
        cleaned = re.sub(r"\s+[-|]\s+[^-|]{2,50}$", "", cleaned).strip()
    return cleaned.lower()


def item_canonical_url_key(record: Dict[str, Any]) -> str:
    """Return canonical URL only when it identifies a specific item rather than the seed listing."""
    canon_url = canonicalize_item_url(record.get("url"))
    if not canon_url:
        return ""
    seed_canon = canonicalize_item_url(record.get("seed_url"))
    if seed_canon and canon_url == seed_canon:
        return ""
    if "://" in canon_url and urlsplit(canon_url).path in ("", "/"):
        return ""
    return canon_url


def is_top_level_record(record: Dict[str, Any]) -> bool:
    """Return True for standalone articles/root posts (not flattened child replies/comments)."""
    if record.get("comment_id"):
        return False
    try:
        depth = int(record.get("reply_depth") or 0)
    except (TypeError, ValueError):
        depth = 0
    return depth == 0


def is_title_dedup_eligible(record: Dict[str, Any]) -> bool:
    """Return True when top-level news headlines may be deduplicated by normalized title."""
    if not is_top_level_record(record):
        return False
    kind = _clean_text(record.get("kind")).lower()
    if kind == "thread":
        return False
    rec_type = _clean_text(record.get("record_type")).lower()
    if rec_type in {"thread_post", "thread_comment", "thread_reply", "error"}:
        return False
    return len(normalize_title_key(record.get("title"))) >= 12


def _new_dedup_state() -> Dict[str, set]:
    return {
        "hashes": set(),
        "src_texts": set(),
        "src_urls": set(),
        "src_titles": set(),
        "url_global": set(),
        "title_global": set(),
        "kw_texts": set(),
        "kw_urls": set(),
        "kw_titles": set(),
        "errors": set(),
    }


def _record_title_variants(rec: Dict[str, Any]) -> Tuple[str, str]:
    t_raw = normalize_title_key(rec.get("title"), strip_publisher_suffix=False)
    is_kw = _clean_text(rec.get("pull_method")).lower() == "keyword"
    t_stripped = normalize_title_key(rec.get("title"), strip_publisher_suffix=is_kw)
    variants = [t for t in (t_raw, t_stripped) if len(t) >= 12]
    return (t_raw, t_stripped if variants else "")


def _register_dedup_record(rec: Dict[str, Any], state: Dict[str, set], check_url_from_history: bool = False) -> None:
    """Populate dedup lookup sets from a previously seen record (without rejecting)."""
    src = _clean_text(rec.get("source")).lower()
    method = _clean_text(rec.get("pull_method")).lower() or "url"
    h = _clean_text(rec.get("item_hash"))
    if h:
        state["hashes"].add(h)

    t_raw = normalize_title_key(rec.get("title"))
    s_norm = _clean_text(rec.get("snippet")).lower()
    c_norm = _clean_text(rec.get("content")).lower()
    if t_raw or s_norm or c_norm:
        state["src_texts"].add((src, t_raw, s_norm, c_norm))
        if method == "keyword":
            state["kw_texts"].add((t_raw, s_norm, c_norm))

    top_level = is_top_level_record(rec)
    url_key = (
        canonicalize_item_url(rec.get("url"))
        if check_url_from_history
        else (item_canonical_url_key(rec) if top_level else "")
    )
    if top_level and url_key and not ("://" in url_key and urlsplit(url_key).path in ("", "/")):
        state["src_urls"].add((src, url_key))
        if method == "keyword":
            state["kw_urls"].add(url_key)
        else:
            state["url_global"].add(url_key)

    if is_title_dedup_eligible(rec):
        t_full, t_stripped = _record_title_variants(rec)
        for tv in {t for t in (t_full, t_stripped) if len(t) >= 12}:
            state["src_titles"].add((src, tv))
            if method == "keyword":
                state["kw_titles"].add(tv)
            else:
                state["title_global"].add(tv)


def _check_and_add_dedup(rec: Dict[str, Any], state: Dict[str, set]) -> bool:
    """Return True if rec is unique (and record it in state); False if duplicate."""
    src = _clean_text(rec.get("source")).lower()
    method = _clean_text(rec.get("pull_method")).lower() or "url"
    if rec.get("success") is False:
        err_key = (src, canonicalize_item_url(rec.get("url")), _clean_text(rec.get("error")).lower())
        if err_key in state["errors"]:
            return False
        state["errors"].add(err_key)
        return True

    h = _clean_text(rec.get("item_hash"))
    if h and h in state["hashes"]:
        return False

    t_raw = normalize_title_key(rec.get("title"))
    s_norm = _clean_text(rec.get("snippet")).lower()
    c_norm = _clean_text(rec.get("content")).lower()
    has_text = bool(t_raw or s_norm or c_norm)

    if method == "keyword":
        if has_text and (t_raw, s_norm, c_norm) in state["kw_texts"]:
            return False
        if has_text and (src, t_raw, s_norm, c_norm) in state["src_texts"]:
            return False
    else:
        if has_text and (src, t_raw, s_norm, c_norm) in state["src_texts"]:
            return False

    top_level = is_top_level_record(rec)
    url_key = item_canonical_url_key(rec) if top_level else ""
    if url_key:
        if method == "keyword":
            if url_key in state["url_global"] or url_key in state["kw_urls"]:
                return False
        elif (src, url_key) in state["src_urls"]:
            return False

    title_eligible = is_title_dedup_eligible(rec)
    t_variants: set[str] = set()
    if title_eligible:
        t_full, t_stripped = _record_title_variants(rec)
        t_variants = {t for t in (t_full, t_stripped) if len(t) >= 12}
        if method == "keyword":
            if any(tv in state["title_global"] or tv in state["kw_titles"] for tv in t_variants):
                return False
        else:
            if any((src, tv) in state["src_titles"] for tv in t_variants):
                return False

    # Not a duplicate -> register in state
    if h:
        state["hashes"].add(h)
    if has_text:
        state["src_texts"].add((src, t_raw, s_norm, c_norm))
        if method == "keyword":
            state["kw_texts"].add((t_raw, s_norm, c_norm))
    if url_key:
        state["src_urls"].add((src, url_key))
        if method == "keyword":
            state["kw_urls"].add(url_key)
        else:
            state["url_global"].add(url_key)
    for tv in t_variants:
        state["src_titles"].add((src, tv))
        if method == "keyword":
            state["kw_titles"].add(tv)
        else:
            state["title_global"].add(tv)
    return True


def deduplicate_crawled_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate within a single crawl pull while preserving URL-method priority:
    pull_method='url' items are always evaluated before pull_method='keyword' items
    so matching records from keyword searches are dropped, and duplicates across
    keyword search engines are eliminated.
    """
    url_first = [r for r in records if _clean_text(r.get("pull_method")).lower() != "keyword"]
    kw_after = [r for r in records if _clean_text(r.get("pull_method")).lower() == "keyword"]

    state = _new_dedup_state()
    deduped: List[Dict[str, Any]] = []
    for rec in (*url_first, *kw_after):
        if _check_and_add_dedup(rec, state):
            deduped.append(rec)
    return deduped


def _match_keywords(keywords: Sequence[str], *fields: Any) -> List[str]:
    if not keywords:
        return []
    haystack = " ".join(_clean_text(f) for f in fields if f).lower()
    if not haystack:
        return []
    matched: List[str] = []
    for kw in keywords:
        if kw.lower() in haystack:
            matched.append(kw)
    return matched


class Crawl4AINewsThreadsCrawler:
    """
    Configurable Crawl4AI news and discussion-thread crawler.

    Designed as a reusable library module (analogous to SentimentAttentionMonitor)
    that can be orchestrated by a downstream pipeline block under main.py.
    """

    def __init__(
        self,
        config: Crawl4AICrawlerConfig,
        crawler_factory: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self._crawler_factory = crawler_factory
        self._http_get = http_get
        self._start_date = _parse_optional_iso_date(config.start_date, "start_date")
        self._end_date = _parse_optional_iso_date(config.end_date, "end_date")
        if self._start_date and self._end_date and self._start_date > self._end_date:
            raise ValueError(
                f"start_date ({self._start_date.isoformat()}) cannot be after "
                f"end_date ({self._end_date.isoformat()})."
            )

    def effective_url_sources(self) -> List[Crawl4AISourceConfig]:
        """Return enabled URL-method sources (plus top-level direct_targets if configured)."""
        if not self.config.crawl_url_sources:
            return []
        sources = [s for s in self.config.sources if s.enabled and s.pull_method != "keyword"]
        if self.config.urls or (self.config.keywords and self.config.search_url_templates):
            sources.append(
                Crawl4AISourceConfig(
                    name="direct_targets",
                    kind=self.config.default_kind,
                    pull_method="url",
                    urls=list(self.config.urls),
                    keywords=list(self.config.keywords),
                    search_url_templates=list(self.config.search_url_templates),
                    enabled=True,
                )
            )
        return sources

    def effective_search_engines(self) -> List[Crawl4AISourceConfig]:
        """Return enabled keyword search engines when keyword_search_enabled and keywords exist."""
        if not self.config.keyword_search_enabled:
            return []
        overrides = self.config.search_engine_overrides
        engines: List[Crawl4AISourceConfig] = []
        for eng in self.config.search_engines:
            enabled = eng.enabled
            if overrides is not None:
                if eng.name in overrides:
                    enabled = bool(overrides[eng.name])
            if not enabled:
                continue
            kws = self._effective_keywords(eng)
            if kws and eng.search_url_templates:
                eng.pull_method = "keyword"
                engines.append(eng)
        return engines

    def effective_sources(self) -> List[Crawl4AISourceConfig]:
        """Return all active sources (both URL-method sources and keyword search engines)."""
        return [*self.effective_url_sources(), *self.effective_search_engines()]

    def _effective_keywords(self, source: Crawl4AISourceConfig) -> List[str]:
        return _dedupe_preserve_order([*self.config.keywords, *source.keywords])

    def resolve_source_urls(self, source: Crawl4AISourceConfig) -> List[str]:
        """Resolve explicit URLs and expand keyword search URL templates."""
        urls: List[str] = list(source.urls)
        keywords = self._effective_keywords(source)
        start_str = self._start_date.isoformat() if self._start_date else ""
        end_str = self._end_date.isoformat() if self._end_date else ""

        if keywords and source.search_url_templates:
            for kw in keywords:
                encoded_kw = quote_plus(kw)
                for tmpl in source.search_url_templates:
                    expanded = tmpl.format(
                        keyword=encoded_kw,
                        query=encoded_kw,
                        keyword_raw=kw,
                        start_date=start_str,
                        end_date=end_str,
                    )
                    urls.append(expanded)

        return _dedupe_preserve_order(urls)

    def _build_browser_config(self) -> Any:
        if BrowserConfig is None:
            raise ImportError(
                "crawl4ai is required to instantiate AsyncWebCrawler. Install with `pip install crawl4ai`."
            )
        kwargs: Dict[str, Any] = {
            "headless": self.config.headless,
            "enable_stealth": self.config.enable_stealth,
            "verbose": False,
        }
        if self.config.user_agent:
            kwargs["user_agent"] = self.config.user_agent
        if self.config.storage_state_path:
            ss_path = Path(self.config.storage_state_path)
            if ss_path.is_file():
                kwargs["storage_state"] = str(ss_path)
            else:
                print(
                    f"[WARN] Configured storage_state_path not found ({ss_path}); "
                    "continuing without saved session cookies."
                )
        if self.config.use_persistent_context:
            kwargs["use_persistent_context"] = True
        if self.config.user_data_dir:
            kwargs["user_data_dir"] = self.config.user_data_dir
        return BrowserConfig(**kwargs)

    def _build_run_config(self, source: Crawl4AISourceConfig) -> Any:
        if CrawlerRunConfig is None:
            raise ImportError(
                "crawl4ai is required to instantiate CrawlerRunConfig. Install with `pip install crawl4ai`."
            )
        strategy = None
        if source.css_schema is not None:
            if JsonCssExtractionStrategy is None:
                raise ImportError("JsonCssExtractionStrategy is unavailable in installed crawl4ai.")
            strategy = JsonCssExtractionStrategy(source.css_schema)

        cache_mode = CacheMode.BYPASS if self.config.bypass_cache else CacheMode.ENABLED
        return CrawlerRunConfig(
            word_count_threshold=self.config.word_count_threshold,
            css_selector=source.css_selector,
            extraction_strategy=strategy,
            cache_mode=cache_mode,
            page_timeout=self.config.page_timeout_ms,
            delay_before_return_html=self.config.delay_before_return_html,
            wait_until=self.config.wait_until,
        )

    def _in_date_window(self, item_date: Optional[dt.date]) -> bool:
        if item_date is None:
            return self.config.keep_undated_items
        if self._start_date is not None and item_date < self._start_date:
            return False
        if self._end_date is not None and item_date > self._end_date:
            return False
        return True

    def _make_record(
        self,
        *,
        source: Crawl4AISourceConfig,
        record_type: str,
        url: str,
        seed_url: str,
        title: str,
        author: Optional[str],
        published_at: Optional[str],
        item_date: Optional[dt.date],
        thread_id: Optional[str],
        comment_id: Optional[str],
        parent_id: Optional[str],
        reply_depth: int,
        score: Optional[float],
        upvotes: Optional[float],
        comment_count: Optional[float],
        section_tag: Optional[str],
        raw_snippet: Any,
        raw_content: str,
        matched_keywords: List[str],
        crawled_at: str,
        success: bool = True,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        if source.headlines_only:
            snippet = ""
            content = ""
        else:
            snippet = (
                _build_snippet(raw_snippet, raw_content, self.config.snippet_max_chars)
                if self.config.include_snippets
                else ""
            )
            content = raw_content if self.config.include_live_content else ""
        return {
            "Date": item_date.isoformat() if item_date is not None else None,
            "published_at": published_at,
            "source": source.name,
            "pull_method": source.pull_method,
            "kind": source.kind,
            "record_type": record_type,
            "url": url,
            "seed_url": seed_url,
            "title": title,
            "author": author,
            "thread_id": thread_id,
            "comment_id": comment_id,
            "parent_id": parent_id,
            "reply_depth": reply_depth,
            "score": score,
            "upvotes": upvotes,
            "comment_count": comment_count,
            "section_tag": section_tag,
            "snippet": snippet,
            "content": content,
            "matched_keywords": matched_keywords,
            "success": success,
            "error": error,
            "crawled_at": crawled_at,
        }

    def _flatten_thread_replies(
        self,
        *,
        source: Crawl4AISourceConfig,
        item: Dict[str, Any],
        page_url: str,
        seed_url: str,
        metadata: Dict[str, Any],
        fallback_content: str,
        keywords: List[str],
        crawled_at: str,
    ) -> List[Dict[str, Any]]:
        """Flatten a thread post and any nested replies/comments into uniform records."""
        records: List[Dict[str, Any]] = []
        thread_id = _clean_text(item.get("thread_id") or item.get("id")) or page_url
        title = _clean_text(item.get("title") or metadata.get("title"))
        post_url = _clean_text(item.get("url")) or page_url
        if post_url and not post_url.startswith(("http://", "https://")):
            post_url = urljoin(page_url, post_url)
        post_author = _clean_text(item.get("author")) or None

        raw_ts = (
            item.get("published_at")
            or item.get("created_at")
            or item.get("timestamp")
            or item.get("date")
        )
        pub_at, item_date = _parse_item_timestamp(raw_ts)
        if item_date is None and pub_at is None:
            pub_at, item_date = _extract_metadata_timestamp(metadata)

        post_content = str(
            item.get("content") or item.get("body") or item.get("selftext") or item.get("text") or ""
        ).strip()
        if not post_content and not title:
            post_content = fallback_content
        post_snippet_raw = item.get("snippet") or item.get("summary") or metadata.get("description")
        post_score = _coerce_score(item.get("score") or item.get("upvotes") or item.get("likes"))
        post_upvotes = _coerce_nonneg_count(item.get("upvotes") if item.get("upvotes") is not None else item.get("score"))
        initial_replies = item.get("comments") or item.get("replies") or []
        if not isinstance(initial_replies, list):
            initial_replies = []
        post_comments = _coerce_nonneg_count(
            item.get("comment_count")
            if item.get("comment_count") is not None
            else (item.get("num_comments") if item.get("num_comments") is not None else len(initial_replies))
        )
        section_tag = _clean_text(item.get("section_tag") or metadata.get("article:section")) or None
        post_kw = _match_keywords(keywords, title, post_snippet_raw, post_content, post_author)

        records.append(
            self._make_record(
                source=source,
                record_type="thread_post",
                url=post_url,
                seed_url=seed_url,
                title=title,
                author=post_author,
                published_at=pub_at,
                item_date=item_date,
                thread_id=thread_id,
                comment_id=None,
                parent_id=None,
                reply_depth=0,
                score=post_score,
                upvotes=post_upvotes if post_upvotes is not None else 0.0,
                comment_count=post_comments if post_comments is not None else 0.0,
                section_tag=section_tag,
                raw_snippet=post_snippet_raw,
                raw_content=post_content,
                matched_keywords=post_kw,
                crawled_at=crawled_at,
            )
        )

        # Iteratively flatten arbitrary reply/comment trees (comments / replies / children)
        stack: List[Tuple[Dict[str, Any], Optional[str], int]] = [
            (reply, thread_id, 1)
            for reply in reversed(initial_replies)
            if isinstance(reply, dict)
        ]
        auto_idx = 0
        while stack:
            reply, parent_id, depth = stack.pop()
            auto_idx += 1
            comment_id = _clean_text(reply.get("comment_id") or reply.get("id")) or f"{thread_id}#r{auto_idx}"
            reply_author = _clean_text(reply.get("author")) or None
            reply_url = _clean_text(reply.get("url")) or post_url
            r_raw_ts = (
                reply.get("created_at")
                or reply.get("published_at")
                or reply.get("timestamp")
                or reply.get("date")
            )
            r_pub_at, r_date = _parse_item_timestamp(r_raw_ts)
            if r_date is None and r_pub_at is None:
                r_pub_at, r_date = pub_at, item_date

            r_content = str(
                reply.get("content") or reply.get("body") or reply.get("text") or ""
            ).strip()
            r_snippet_raw = reply.get("snippet") or reply.get("summary")
            r_score = _coerce_score(reply.get("score") or reply.get("upvotes") or reply.get("likes"))
            r_upvotes = _coerce_nonneg_count(reply.get("upvotes") if reply.get("upvotes") is not None else reply.get("score"))
            nested = reply.get("replies") or reply.get("comments") or reply.get("children") or []
            if not isinstance(nested, list):
                nested = []
            r_comments = _coerce_nonneg_count(
                reply.get("comment_count") if reply.get("comment_count") is not None else len(nested)
            )
            r_kw = _match_keywords(keywords, title, r_snippet_raw, r_content, reply_author)

            records.append(
                self._make_record(
                    source=source,
                    record_type="thread_reply",
                    url=reply_url,
                    seed_url=seed_url,
                    title=title,
                    author=reply_author,
                    published_at=r_pub_at,
                    item_date=r_date,
                    thread_id=thread_id,
                    comment_id=comment_id,
                    parent_id=parent_id,
                    reply_depth=depth,
                    score=r_score,
                    upvotes=r_upvotes if r_upvotes is not None else 0.0,
                    comment_count=r_comments if r_comments is not None else 0.0,
                    section_tag=section_tag,
                    raw_snippet=r_snippet_raw,
                    raw_content=r_content,
                    matched_keywords=r_kw,
                    crawled_at=crawled_at,
                )
            )

            for child in reversed(nested):
                if isinstance(child, dict):
                    stack.append((child, comment_id, depth + 1))

        return records

    def _normalize_extracted_items(
        self,
        *,
        source: Crawl4AISourceConfig,
        items: List[Dict[str, Any]],
        page_url: str,
        seed_url: str,
        metadata: Dict[str, Any],
        fallback_content: str,
        keywords: List[str],
        crawled_at: str,
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if source.kind == "thread" or "comments" in item or "replies" in item:
                records.extend(
                    self._flatten_thread_replies(
                        source=source,
                        item=item,
                        page_url=page_url,
                        seed_url=seed_url,
                        metadata=metadata,
                        fallback_content=fallback_content,
                        keywords=keywords,
                        crawled_at=crawled_at,
                    )
                )
                continue

            item_url = _clean_text(item.get("url") or item.get("link")) or page_url
            if item_url and not item_url.startswith(("http://", "https://")):
                item_url = urljoin(page_url, item_url)
            title = _clean_text(item.get("title") or item.get("headline") or metadata.get("title"))
            author = _clean_text(item.get("author") or item.get("byline")) or None
            raw_ts = (
                item.get("published_at")
                or item.get("created_at")
                or item.get("date")
                or item.get("timestamp")
            )
            pub_at, item_date = _parse_item_timestamp(raw_ts)
            if item_date is None and pub_at is None:
                pub_at, item_date = _extract_metadata_timestamp(metadata)
            if item_date is None and item_url:
                url_date_match = re.search(r"/(20\d{2}-\d{2}-\d{2})/", item_url)
                if url_date_match:
                    pub_at, item_date = _parse_item_timestamp(url_date_match.group(1))

            section_tag = _clean_text(item.get("section_tag") or metadata.get("article:section")) or None
            item_body = str(item.get("content") or item.get("body") or item.get("text") or "").strip()
            content = (
                ""
                if source.headlines_only
                else (item_body if (item_body or title) else fallback_content)
            )
            if not title and not content:
                continue
            raw_snippet = (
                ""
                if source.headlines_only
                else (
                    item.get("snippet")
                    or item.get("summary")
                    or item.get("description")
                    or metadata.get("description")
                )
            )
            score = _coerce_score(item.get("score"))
            matched_kw = _match_keywords(keywords, title, raw_snippet, content, author, section_tag)

            records.append(
                self._make_record(
                    source=source,
                    record_type="news_article",
                    url=item_url,
                    seed_url=seed_url,
                    title=title,
                    author=author,
                    published_at=pub_at,
                    item_date=item_date,
                    thread_id=None,
                    comment_id=None,
                    parent_id=None,
                    reply_depth=0,
                    score=score,
                    upvotes=None,
                    comment_count=None,
                    section_tag=section_tag,
                    raw_snippet=raw_snippet,
                    raw_content=content,
                    matched_keywords=matched_kw,
                    crawled_at=crawled_at,
                )
            )
        return records

    def _apply_record_filters(
        self,
        source: Crawl4AISourceConfig,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        keywords = self._effective_keywords(source)
        should_filter_kw = (
            source.filter_by_keywords
            if source.filter_by_keywords is not None
            else self.config.filter_by_keywords
        )
        filtered: List[Dict[str, Any]] = []
        for rec in records:
            item_date = _parse_optional_iso_date(rec.get("Date"), "Date")
            if not self._in_date_window(item_date):
                continue
            if should_filter_kw and keywords and not rec.get("matched_keywords"):
                continue
            filtered.append(rec)
        return filtered

    def normalize_crawl_result(
        self,
        source: Crawl4AISourceConfig,
        result: Any,
        seed_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Normalize a single Crawl4AI CrawlResult into flat news/thread records."""
        crawled_at = dt.datetime.now(dt.timezone.utc).isoformat()
        page_url = _clean_text(getattr(result, "redirected_url", None) or getattr(result, "url", ""))
        resolved_seed = seed_url or page_url
        keywords = self._effective_keywords(source)

        if not getattr(result, "success", False):
            return [
                self._make_record(
                    source=source,
                    record_type="error",
                    url=page_url,
                    seed_url=resolved_seed,
                    title="",
                    author=None,
                    published_at=None,
                    item_date=None,
                    thread_id=None,
                    comment_id=None,
                    parent_id=None,
                    reply_depth=0,
                    score=None,
                    upvotes=None,
                    comment_count=None,
                    section_tag=None,
                    raw_snippet="",
                    raw_content="",
                    matched_keywords=[],
                    crawled_at=crawled_at,
                    success=False,
                    error=_clean_text(getattr(result, "error_message", None)) or "Crawl failed",
                )
            ]

        metadata = getattr(result, "metadata", None) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        md_content = "" if source.headlines_only else _extract_markdown_text(result)

        raw_extracted = getattr(result, "extracted_content", None)
        records: List[Dict[str, Any]] = []
        if raw_extracted:
            try:
                parsed = json.loads(raw_extracted) if isinstance(raw_extracted, str) else raw_extracted
            except (TypeError, json.JSONDecodeError):
                parsed = None

            if isinstance(parsed, dict):
                parsed_list = [parsed]
            elif isinstance(parsed, list):
                parsed_list = [x for x in parsed if isinstance(x, dict)]
            else:
                parsed_list = []

            if parsed_list:
                records = self._normalize_extracted_items(
                    source=source,
                    items=parsed_list,
                    page_url=page_url,
                    seed_url=resolved_seed,
                    metadata=metadata,
                    fallback_content=md_content,
                    keywords=keywords,
                    crawled_at=crawled_at,
                )

        if not records:
            if "/login" in page_url.lower():
                return [
                    self._make_record(
                        source=source,
                        record_type="error",
                        url=page_url,
                        seed_url=resolved_seed,
                        title="",
                        author=None,
                        published_at=None,
                        item_date=None,
                        thread_id=None,
                        comment_id=None,
                        parent_id=None,
                        reply_depth=0,
                        score=None,
                        upvotes=None,
                        comment_count=None,
                        section_tag=None,
                        raw_snippet="",
                        raw_content="",
                        matched_keywords=[],
                        crawled_at=crawled_at,
                        success=False,
                        error="Redirected to login page",
                    )
                ]
            title = _clean_text(metadata.get("title") or metadata.get("og:title"))
            pub_at, item_date = _extract_metadata_timestamp(metadata)
            section_tag = _clean_text(metadata.get("article:section")) or None
            raw_snippet = "" if source.headlines_only else (metadata.get("description") or metadata.get("og:description"))
            matched_kw = _match_keywords(keywords, title, raw_snippet, md_content, section_tag)
            rec_type = "thread_post" if source.kind == "thread" else "news_article"
            records = [
                self._make_record(
                    source=source,
                    record_type=rec_type,
                    url=page_url,
                    seed_url=resolved_seed,
                    title=title,
                    author=_clean_text(metadata.get("author")) or None,
                    published_at=pub_at,
                    item_date=item_date,
                    thread_id=page_url if source.kind == "thread" else None,
                    comment_id=None,
                    parent_id=None,
                    reply_depth=0,
                    score=None,
                    upvotes=0.0 if source.kind == "thread" else None,
                    comment_count=0.0 if source.kind == "thread" else None,
                    section_tag=section_tag,
                    raw_snippet=raw_snippet,
                    raw_content=md_content,
                    matched_keywords=matched_kw,
                    crawled_at=crawled_at,
                )
            ]

        return self._apply_record_filters(source, records)

    def fetch_rss_source(self, source: Crawl4AISourceConfig) -> List[Dict[str, Any]]:
        """Fetch and normalize an RSS/Atom XML source via requests + feedparser."""
        if feedparser is None:
            raise ImportError("feedparser is required for fetch_mode='rss'. Install with `pip install feedparser`.")

        seed_urls = self.resolve_source_urls(source)
        if not seed_urls:
            return []

        headers = {"User-Agent": self.config.user_agent or "Mozilla/5.0 (compatible; NewsThreadsCrawler/1.0)"}
        timeout_sec = max(1.0, self.config.page_timeout_ms / 1000.0)
        keywords = self._effective_keywords(source)
        crawled_at = dt.datetime.now(dt.timezone.utc).isoformat()
        records: List[Dict[str, Any]] = []

        for feed_url in seed_urls:
            try:
                if self._http_get is not None:
                    raw_bytes = self._http_get(feed_url, headers=headers, timeout=timeout_sec)
                else:
                    if requests is None:
                        raise ImportError("requests is required for RSS fetching.")
                    resp = requests.get(feed_url, headers=headers, timeout=timeout_sec)
                    resp.raise_for_status()
                    raw_bytes = resp.content
                parsed = feedparser.parse(raw_bytes)
            except Exception as exc:
                records.append(
                    self._make_record(
                        source=source,
                        record_type="error",
                        url=feed_url,
                        seed_url=feed_url,
                        title="",
                        author=None,
                        published_at=None,
                        item_date=None,
                        thread_id=None,
                        comment_id=None,
                        parent_id=None,
                        reply_depth=0,
                        score=None,
                        upvotes=None,
                        comment_count=None,
                        section_tag=None,
                        raw_snippet="",
                        raw_content="",
                        matched_keywords=[],
                        crawled_at=crawled_at,
                        success=False,
                        error=str(exc),
                    )
                )
                continue

            entries = list(getattr(parsed, "entries", []) or [])
            if source.max_links > 0:
                entries = entries[: source.max_links]

            for entry in entries:
                title = _clean_text(entry.get("title"))
                item_url = _clean_text(entry.get("link")) or feed_url
                author = _clean_text(entry.get("author")) or None
                raw_ts = entry.get("published") or entry.get("updated") or entry.get("pubDate")
                pub_at, item_date = _parse_item_timestamp(raw_ts)
                tags = entry.get("tags") or []
                section_tag = None
                if isinstance(tags, list) and tags:
                    first_tag = tags[0]
                    section_tag = _clean_text(
                        first_tag.get("term") if isinstance(first_tag, dict) else first_tag
                    ) or None
                raw_summary = entry.get("summary") or entry.get("description") or ""
                # Strip lightweight HTML markup from RSS descriptions
                clean_summary = re.sub(r"<[^>]+>", " ", str(raw_summary))
                matched_kw = _match_keywords(keywords, title, clean_summary, author, section_tag)
                rec_type = "thread_post" if source.kind == "thread" else "news_article"
                records.append(
                    self._make_record(
                        source=source,
                        record_type=rec_type,
                        url=item_url,
                        seed_url=feed_url,
                        title=title,
                        author=author,
                        published_at=pub_at,
                        item_date=item_date,
                        thread_id=item_url if source.kind == "thread" else None,
                        comment_id=None,
                        parent_id=None,
                        reply_depth=0,
                        score=None,
                        upvotes=0.0 if source.kind == "thread" else None,
                        comment_count=0.0 if source.kind == "thread" else None,
                        section_tag=section_tag,
                        raw_snippet=clean_summary,
                        raw_content=clean_summary,
                        matched_keywords=matched_kw,
                        crawled_at=crawled_at,
                    )
                )

        return self._apply_record_filters(source, records)

    def _discover_follow_links(
        self,
        source: Crawl4AISourceConfig,
        results: Sequence[Any],
        already_crawled: Sequence[str],
    ) -> List[str]:
        if not source.follow_links or source.max_links <= 0:
            return []

        pattern = re.compile(source.link_url_pattern) if source.link_url_pattern else None
        seen = set(already_crawled)
        candidates: List[str] = []

        for res in results:
            if not getattr(res, "success", False):
                continue
            base_url = getattr(res, "redirected_url", None) or getattr(res, "url", "")
            links_dict = getattr(res, "links", None) or {}
            if not isinstance(links_dict, dict):
                continue
            for bucket in ("internal", "external"):
                for entry in links_dict.get(bucket, []) or []:
                    href = entry.get("href") if isinstance(entry, dict) else str(entry)
                    href = _clean_text(href)
                    if not href or href.startswith(("#", "javascript:", "mailto:")):
                        continue
                    abs_url = urljoin(base_url, href)
                    if abs_url in seen:
                        continue
                    if pattern and not pattern.search(abs_url):
                        continue
                    seen.add(abs_url)
                    candidates.append(abs_url)
                    if len(candidates) >= source.max_links:
                        return candidates
        return candidates

    async def _run_urls(
        self,
        crawler: Any,
        urls: List[str],
        run_cfg: Any,
    ) -> List[Any]:
        if not urls:
            return []
        if hasattr(crawler, "arun_many"):
            container = await crawler.arun_many(urls=urls, config=run_cfg)
            return list(container)

        sem = asyncio.Semaphore(self.config.max_concurrent)

        async def _fetch_one(target_url: str) -> Any:
            async with sem:
                return await crawler.arun(url=target_url, config=run_cfg)

        return list(await asyncio.gather(*(_fetch_one(u) for u in urls)))

    async def acrawl_source(
        self,
        crawler: Any,
        source: Crawl4AISourceConfig,
    ) -> List[Dict[str, Any]]:
        """Crawl one configured source (plus optional discovered links) asynchronously."""
        seed_urls = self.resolve_source_urls(source)
        if not seed_urls:
            return []

        run_cfg = self._build_run_config(source)
        seed_results = await self._run_urls(crawler, seed_urls, run_cfg)

        records: List[Dict[str, Any]] = []
        follow_candidates = self._discover_follow_links(source, seed_results, seed_urls)
        if follow_candidates:
            follow_results = await self._run_urls(crawler, follow_candidates, run_cfg)
            for res in follow_results:
                records.extend(self.normalize_crawl_result(source, res))
            return records

        for res in seed_results:
            records.extend(self.normalize_crawl_result(source, res))
        return records

    def load_existing_archives(
        self,
        archive_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load previously archived Crawl4AI pull files from the configured archive directory."""
        target_dir = archive_dir or self.config.existing_crawled_dir or self.config.archive_dir
        if not target_dir:
            return []
        root = Path(target_dir)
        if not root.is_dir():
            return []

        source_lookup = {s.name: s for s in self.effective_sources()}
        loaded: List[Dict[str, Any]] = []
        for json_file in sorted(root.glob("*.json")):
            try:
                raw = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items = raw.get("records", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                normalized = {col: rec.get(col) for col in RECORD_COLUMNS}
                if not normalized.get("pull_method"):
                    normalized["pull_method"] = "url"
                if normalized.get("matched_keywords") is None:
                    normalized["matched_keywords"] = []
                if normalized.get("success") is None:
                    normalized["success"] = True
                item_date = _parse_optional_iso_date(normalized.get("Date"), "Date")
                if not self._in_date_window(item_date):
                    continue
                src_name = normalized.get("source")
                src_cfg = source_lookup.get(src_name) if src_name else None
                if src_cfg is not None:
                    keywords = self._effective_keywords(src_cfg)
                    should_filter_kw = (
                        src_cfg.filter_by_keywords
                        if src_cfg.filter_by_keywords is not None
                        else self.config.filter_by_keywords
                    )
                    if should_filter_kw and keywords and not normalized["matched_keywords"]:
                        continue
                loaded.append(normalized)
        return loaded

    def save_source_archives(
        self,
        records: List[Dict[str, Any]],
        archive_dir: Optional[str] = None,
        filename_template: Optional[str] = None,
        run_timestamp: Optional[str] = None,
    ) -> List[Path]:
        """Split records by source and write standalone timestamped archive files."""
        target_dir = archive_dir or self.config.archive_dir
        if not target_dir:
            return []
        tmpl = (
            filename_template
            or self.config.archive_filename_template
            or "{short_name}_{timestamp}_{start_date}_{period}.json"
        )
        root = Path(target_dir)
        root.mkdir(parents=True, exist_ok=True)

        ts_str = run_timestamp or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        start_label = self._start_date.isoformat() if self._start_date else "live"
        if self._start_date and self._end_date:
            period_label = f"{(self._end_date - self._start_date).days + 1}d"
        elif self._start_date:
            period_label = f"{(dt.date.today() - self._start_date).days + 1}d"
        else:
            period_label = "live"

        source_lookup = {s.name: s for s in self.effective_sources()}
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in records:
            src_name = str(rec.get("source") or "unknown")
            grouped.setdefault(src_name, []).append(rec)

        written: List[Path] = []
        for src_name, src_records in grouped.items():
            src_cfg = source_lookup.get(src_name)
            short_name = (
                src_cfg.short_name
                if src_cfg and src_cfg.short_name
                else re.sub(r"[^a-zA-Z0-9]+", "_", src_name.lower()).strip("_") or "src"
            )
            filename = tmpl.format(
                source=src_name,
                short_name=short_name,
                timestamp=ts_str,
                start_date=start_label,
                end_date=self._end_date.isoformat() if self._end_date else "today",
                period=period_label,
            )
            out_path = root / filename
            payload = {
                "archived_at": ts_str,
                "source": src_name,
                "short_name": short_name,
                "kind": src_cfg.kind if src_cfg else (src_records[0].get("kind") if src_records else "news"),
                "start_date": start_label,
                "end_date": self._end_date.isoformat() if self._end_date else None,
                "period": period_label,
                "total_records": len(src_records),
                "records": src_records,
            }
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            written.append(out_path)
        return written

    async def _acrawl_source_group(self, sources: List[Crawl4AISourceConfig]) -> List[Dict[str, Any]]:
        """Execute RSS and HTML crawls for a list of configured sources."""
        if not sources:
            return []
        expanded_sources = [ch for src in sources for ch in src.expand_channels()]
        rss_sources = [s for s in expanded_sources if s.fetch_mode == "rss"]
        html_sources = [s for s in expanded_sources if s.fetch_mode != "rss"]

        group_records: List[Dict[str, Any]] = []
        for source in rss_sources:
            group_records.extend(self.fetch_rss_source(source))

        if html_sources:
            if self._crawler_factory is not None:
                crawler_cm = self._crawler_factory(self._build_browser_config())
            else:
                if AsyncWebCrawler is None:
                    raise ImportError(
                        "crawl4ai is not installed. Run `pip install crawl4ai` to crawl live URLs."
                    )
                crawler_cm = AsyncWebCrawler(config=self._build_browser_config())

            async with crawler_cm as crawler:
                for source in html_sources:
                    group_records.extend(await self.acrawl_source(crawler, source))

        return group_records

    async def acrawl_keyword_searches(self) -> List[Dict[str, Any]]:
        """Search configured keywords across enabled search engines using search_url_templates."""
        engines = self.effective_search_engines()
        if not engines:
            return []
        return await self._acrawl_source_group(engines)

    async def acrawl(self) -> List[Dict[str, Any]]:
        """
        Crawl URL sources and/or keyword search engines asynchronously, then run
        end-of-pull deduplication (preserving URL-method priority over keyword results).
        """
        all_records: List[Dict[str, Any]] = []
        if self.config.use_existing_crawled_data:
            all_records.extend(self.load_existing_archives())
            if self.config.reuse_existing_only:
                return deduplicate_crawled_records(all_records)

        url_sources = self.effective_url_sources()
        if url_sources:
            all_records.extend(await self._acrawl_source_group(url_sources))

        all_records.extend(await self.acrawl_keyword_searches())

        return deduplicate_crawled_records(all_records)

    def load_history_parquet(self, history_path: Optional[str] = None) -> pd.DataFrame:
        """Load existing crawl4ai_items_history.parquet (pure crawled records, no sentiment labels)."""
        target = history_path or self.config.history_parquet_path
        if not target:
            return pd.DataFrame(columns=list(HISTORY_PARQUET_COLUMNS))
        path = Path(target)
        if not path.is_file():
            return pd.DataFrame(columns=list(HISTORY_PARQUET_COLUMNS))
        df = pd.read_parquet(path)
        for col in HISTORY_PARQUET_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[list(HISTORY_PARQUET_COLUMNS)]

    def deduplicate_with_history(
        self,
        records: List[Dict[str, Any]],
        history_path: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        Deduplicate the current pull first (URL priority > Keyword), then merge against
        existing rows in crawl4ai_items_history.parquet and append only newly discovered items.
        """
        target = history_path or self.config.history_parquet_path
        history_df = self.load_history_parquet(target)

        state = _new_dedup_state()
        if not history_df.empty:
            for row in history_df.to_dict(orient="records"):
                _register_dedup_record(row, state, check_url_from_history=True)

        stage1_records = deduplicate_crawled_records(records)
        fallback_date = (
            self.config.end_date
            or self.config.start_date
            or dt.date.today().isoformat()
        )
        new_records: List[Dict[str, Any]] = []
        new_history_rows: List[Dict[str, Any]] = []
        skipped_duplicates = len(records) - len(stage1_records)

        for rec in stage1_records:
            if rec.get("success") is False:
                continue
            source = str(rec.get("source") or "").strip()
            item_text = build_item_text(rec)
            if not item_text:
                continue
            item_hash = str(rec.get("item_hash") or "") or compute_item_hash(source, item_text)
            enriched = dict(rec)
            enriched["item_hash"] = item_hash
            if not enriched.get("pull_method"):
                enriched["pull_method"] = "url"

            if not _check_and_add_dedup(enriched, state):
                skipped_duplicates += 1
                continue

            first_seen_date = str(enriched.get("Date") or fallback_date)
            enriched["Date"] = first_seen_date
            enriched["first_seen_date"] = first_seen_date
            new_records.append(enriched)

            kw_val = enriched.get("matched_keywords")
            kw_str = ",".join(kw_val) if isinstance(kw_val, list) else ("" if kw_val is None else str(kw_val))
            new_history_rows.append(
                {
                    "item_hash": item_hash,
                    "source": source,
                    "pull_method": enriched["pull_method"],
                    "kind": enriched.get("kind"),
                    "record_type": enriched.get("record_type"),
                    "first_seen_date": first_seen_date,
                    "url": enriched.get("url"),
                    "title": enriched.get("title"),
                    "author": enriched.get("author"),
                    "thread_id": enriched.get("thread_id"),
                    "comment_id": enriched.get("comment_id"),
                    "parent_id": enriched.get("parent_id"),
                    "reply_depth": enriched.get("reply_depth"),
                    "score": enriched.get("score"),
                    "upvotes": enriched.get("upvotes"),
                    "comment_count": enriched.get("comment_count"),
                    "section_tag": enriched.get("section_tag"),
                    "snippet": enriched.get("snippet"),
                    "content": enriched.get("content"),
                    "matched_keywords": kw_str,
                    "crawled_at": enriched.get("crawled_at"),
                }
            )

        if new_history_rows:
            add_df = pd.DataFrame(new_history_rows, columns=list(HISTORY_PARQUET_COLUMNS))
            if history_df.empty:
                updated_history = add_df
            else:
                updated_history = pd.concat([history_df, add_df], ignore_index=True)
        else:
            updated_history = history_df

        saved_history_path: Optional[str] = None
        if persist and target:
            out_path = Path(target)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            updated_history[list(HISTORY_PARQUET_COLUMNS)].to_parquet(out_path, index=False)
            saved_history_path = str(out_path)

        return {
            "new_records": new_records,
            "skipped_duplicates": skipped_duplicates,
            "history_df": updated_history,
            "history_parquet_path": saved_history_path,
        }

    def crawl(self) -> List[Dict[str, Any]]:
        """Synchronous wrapper around acrawl() safe for both CLI and running event loops."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.acrawl())

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self.acrawl())).result()

    def to_dataframe(self, records: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
        """Convert flat crawled records to a standardized DataFrame."""
        rows = self.crawl() if records is None else records
        if not rows:
            return pd.DataFrame(columns=list(RECORD_COLUMNS))
        df = pd.DataFrame(rows)
        for col in RECORD_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[list(RECORD_COLUMNS)]
        return df

    def save_json(
        self,
        records: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        previous_output_path: Optional[str] = None,
    ) -> Path:
        """Write crawled records to a configured JSON path, merging when previous_output_json_path exists."""
        resolved = output_path or self.config.output_json_path
        if not resolved:
            raise ValueError(
                "output_json_path must be specified in config or arguments (no hardcoded filename)."
            )
        prev_resolved = (
            previous_output_path
            if previous_output_path is not None
            else self.config.previous_output_json_path
        )
        merged_records = list(records)
        if prev_resolved and Path(prev_resolved).is_file():
            try:
                old_payload = json.loads(Path(prev_resolved).read_text(encoding="utf-8"))
                old_records = old_payload.get("records", []) if isinstance(old_payload, dict) else []
                if isinstance(old_records, list) and old_records:
                    merged_records = deduplicate_crawled_records([*old_records, *merged_records])
            except Exception:
                pass

        target = Path(resolved)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "start_date": self.config.start_date,
            "end_date": self.config.end_date,
            "keywords": list(self.config.keywords),
            "total_records": len(merged_records),
            "records": merged_records,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def save_csv(
        self,
        df: pd.DataFrame,
        output_path: Optional[str] = None,
        previous_output_path: Optional[str] = None,
    ) -> Path:
        """Write flat crawled records DataFrame to a configured CSV path, merging when previous_output_csv_path exists."""
        resolved = output_path or self.config.output_csv_path
        if not resolved:
            raise ValueError(
                "output_csv_path must be specified in config or arguments (no hardcoded filename)."
            )
        prev_resolved = (
            previous_output_path
            if previous_output_path is not None
            else self.config.previous_output_csv_path
        )
        export_df = df.copy()
        if prev_resolved and Path(prev_resolved).is_file():
            try:
                old_df = pd.read_csv(prev_resolved)
                if not old_df.empty:
                    old_recs = old_df.where(pd.notna(old_df), None).to_dict(orient="records")
                    new_recs = (
                        export_df.where(pd.notna(export_df), None).to_dict(orient="records")
                        if not export_df.empty
                        else []
                    )
                    merged_recs = deduplicate_crawled_records([*old_recs, *new_recs])
                    export_df = self.to_dataframe(merged_recs)
            except Exception:
                pass

        target = Path(resolved)
        target.parent.mkdir(parents=True, exist_ok=True)
        if "matched_keywords" in export_df.columns:
            export_df["matched_keywords"] = export_df["matched_keywords"].apply(
                lambda v: ",".join(v) if isinstance(v, list) else ("" if v is None else str(v))
            )
        export_df.to_csv(target, index=False)
        return target

    def run(self, save_outputs: bool = False) -> Dict[str, Any]:
        """
        Execute crawl, run intra-pull and cross-pull deduplication against
        crawl4ai_items_history.parquet, and optionally save JSON/CSV/archive outputs.
        """
        pulled_records = self.crawl()
        dedup = self.deduplicate_with_history(
            pulled_records,
            history_path=self.config.history_parquet_path,
            persist=bool(save_outputs and self.config.history_parquet_path),
        )
        new_records = dedup["new_records"]
        output_records = new_records if self.config.history_parquet_path else pulled_records
        df = self.to_dataframe(output_records)

        saved_json: Optional[str] = None
        saved_csv: Optional[str] = None
        archive_paths: List[str] = []
        if save_outputs:
            if self.config.output_json_path:
                saved_json = str(self.save_json(output_records))
            if self.config.output_csv_path:
                saved_csv = str(self.save_csv(df))
            if self.config.archive_dir:
                archive_paths = [str(p) for p in self.save_source_archives(output_records)]

        return {
            "records": output_records,
            "new_records": new_records,
            "dataframe": df,
            "total_records": len(output_records),
            "skipped_duplicates": dedup["skipped_duplicates"],
            "history_parquet_path": dedup["history_parquet_path"] or self.config.history_parquet_path,
            "output_json_path": saved_json,
            "output_csv_path": saved_csv,
            "archive_paths": archive_paths,
        }


def capture_browser_storage_state(
    login_url: str,
    output_path: str,
    user_agent: Optional[str] = None,
) -> Path:
    """
    Launch a visible Playwright Chromium window so the user can manually log in
    (e.g., to Reddit) and save the resulting session cookies to storage_state JSON.
    """
    from playwright.sync_api import sync_playwright

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        ctx_kwargs: Dict[str, Any] = {}
        if user_agent:
            ctx_kwargs["user_agent"] = user_agent
        context = browser.new_context(**ctx_kwargs)
        page = context.new_page()
        page.goto(login_url, wait_until="domcontentloaded")
        print(
            f"[INFO] Browser opened at {login_url}. Complete sign-in in the browser window, "
            "then press Enter here to save session state..."
        )
        input()
        context.storage_state(path=str(target))
        browser.close()
    print(f"[INFO] Saved browser storage_state to {target}")
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Crawl4AI news/threads helper (e.g. capture manual login storage_state)."
    )
    parser.add_argument(
        "--login-url",
        required=True,
        help="URL to open in a visible browser for manual sign-in.",
    )
    parser.add_argument(
        "--save-storage-state",
        required=True,
        help="Path to write Playwright storage_state JSON (e.g. inputs/reddit_storage_state.json).",
    )
    parser.add_argument(
        "--user-agent",
        default=None,
        help="Optional User-Agent string for the browser context.",
    )
    args = parser.parse_args()
    capture_browser_storage_state(
        login_url=args.login_url,
        output_path=args.save_storage_state,
        user_agent=args.user_agent,
    )
