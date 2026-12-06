"""Company news from free RSS feeds (Yahoo Finance headlines and Google News search)."""

from __future__ import annotations

import html
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

from .fetch import FetchError, HttpFetcher

YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
GOOGLE_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
NEWS_TTL = 30 * 60


@dataclass(frozen=True)
class NewsItem:
    title: str
    url: str
    published: str  # ISO 8601, or "" when the feed gives no date
    publisher: str
    summary: str

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_html(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(html.unescape(value).split())


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def parse_rss(xml_bytes: bytes, default_publisher: str = "") -> list[tuple[NewsItem, datetime | None]]:
    """Parse an RSS 2.0 feed into news items. Malformed feeds return an empty list."""
    try:
        root = ET.fromstring(xml_bytes)  # noqa: S314 - stdlib expat (>=2.4.1) guards entity expansion
    except ET.ParseError:
        return []
    items: list[tuple[NewsItem, datetime | None]] = []
    for node in root.iter("item"):
        title = _strip_html(node.findtext("title") or "")
        link = (node.findtext("link") or "").strip()
        if not title or not link:
            continue
        source = node.find("source")
        publisher = (source.text or "").strip() if source is not None else default_publisher
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(publisher) - 3].strip()
        published = _parse_date(node.findtext("pubDate"))
        summary = _strip_html(node.findtext("description") or "")
        if summary.lower().startswith(title.lower()):
            summary = summary[len(title):].strip(" -")
        items.append(
            (
                NewsItem(
                    title=title,
                    url=link,
                    published=published.isoformat() if published else "",
                    publisher=publisher,
                    summary=summary[:1000],
                ),
                published,
            )
        )
    return items


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())[:80]


class NewsClient:
    def __init__(self, fetcher: HttpFetcher) -> None:
        self.fetcher = fetcher

    def feed_urls(self, ticker: str, company_name: str = "", days: int = 30) -> list[tuple[str, str]]:
        ticker = ticker.strip().upper()
        name = re.sub(r"\b(inc|corp|corporation|co|ltd|plc|holdings|group)\b\.?", "", company_name, flags=re.I)
        name = " ".join(name.replace(",", " ").split())
        query = f'"{name}" OR {ticker} stock when:{days}d' if name else f"{ticker} stock when:{days}d"
        return [
            (YAHOO_RSS.format(ticker=urllib.parse.quote(ticker)), "Yahoo Finance"),
            (GOOGLE_RSS.format(query=urllib.parse.quote(query)), ""),
        ]

    def company_news(
        self,
        ticker: str,
        company_name: str = "",
        days: int = 30,
        limit: int = 15,
        now: datetime | None = None,
    ) -> list[NewsItem]:
        now = now or datetime.now(UTC)
        cutoff = now - timedelta(days=days)
        seen: set[str] = set()
        collected: list[tuple[NewsItem, datetime | None]] = []
        errors: list[str] = []
        for url, publisher in self.feed_urls(ticker, company_name, days):
            try:
                feed = self.fetcher.get(url, ttl=NEWS_TTL)
            except FetchError as exc:
                errors.append(str(exc))
                continue
            for item, published in parse_rss(feed, publisher):
                if published is not None and published < cutoff:
                    continue
                key = _title_key(item.title)
                if key in seen:
                    continue
                seen.add(key)
                collected.append((item, published))
        if not collected and errors:
            raise FetchError("; ".join(errors))
        oldest = datetime.min.replace(tzinfo=UTC)
        collected.sort(key=lambda pair: pair[1] or oldest, reverse=True)
        return [item for item, _ in collected[:limit]]
