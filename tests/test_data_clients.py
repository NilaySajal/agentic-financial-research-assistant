import pytest

from finresearch.edgar import EdgarClient, EdgarError
from finresearch.fetch import FetchError, HttpFetcher
from finresearch.news import NewsClient, parse_rss
from tests.conftest import FIXED_NOW
from tests.fixtures import data


def test_resolve_ticker_case_and_dots(fetcher):
    client = EdgarClient(fetcher)
    assert client.resolve("acme").name == data.NAME
    assert client.resolve("BRK.B").cik == 7654321
    with pytest.raises(EdgarError, match="Unknown ticker"):
        client.resolve("NOPE")


def test_filings_filter_form_and_skip_amendments(fetcher):
    client = EdgarClient(fetcher)
    tenk = client.filings("ACME", "10-K", limit=5)
    assert [f.accession for f in tenk] == [data.K_ACCESSION]
    assert tenk[0].url.endswith(f"/{data.CIK}/{data.K_ACCESSION.replace('-', '')}/{data.K_DOC}")
    tenq = client.filings("ACME", "10-Q", limit=5)
    assert [f.filed for f in tenq] == ["2026-06-05", "2025-12-05"]
    with pytest.raises(EdgarError):
        client.filings("ACME", "8-K")


def test_section_payload(fetcher):
    result = EdgarClient(fetcher).section("ACME", data.K_ACCESSION, "mdna", max_chars=100)
    assert result["form"] == "10-K" and result["truncated"] is True
    assert len(result["text"]) == 100


def test_section_rejects_business_for_10q(fetcher):
    with pytest.raises(EdgarError, match="not available"):
        EdgarClient(fetcher).section("ACME", data.Q_ACCESSION, "business")


def test_user_agent_required_online(tmp_path):
    with pytest.raises(EdgarError, match="SEC_USER_AGENT"):
        EdgarClient(HttpFetcher("no-email", tmp_path))


def test_offline_cache_miss(tmp_path):
    with pytest.raises(FetchError, match="Offline"):
        HttpFetcher("a b@c.com", tmp_path, offline=True).get("https://example.com/x")


def test_parse_rss_strips_publisher_suffix():
    items = parse_rss(data.GOOGLE_RSS)
    assert items[1][0].title == "Acme Robotics faces supplier delays in Taiwan"
    assert items[1][0].publisher == "Bloomberg"


def test_company_news_dedupes_and_filters_by_date(fetcher):
    items = NewsClient(fetcher).company_news(data.TICKER, data.NAME, days=30, now=FIXED_NOW)
    titles = [i.title for i in items]
    assert titles == [
        "Acme Robotics faces supplier delays in Taiwan",
        "Acme Robotics wins $150 million contract with national grocery chain",
    ]


def test_malformed_feed_returns_empty():
    assert parse_rss(b"<rss><channel><item>") == []


def test_non_https_urls_are_refused(tmp_path):
    fetcher = HttpFetcher("a b@c.com", tmp_path)
    for url in ("file:///etc/passwd", "http://example.com", "ftp://example.com/x"):
        with pytest.raises(FetchError, match="non-HTTPS"):
            fetcher.get(url)