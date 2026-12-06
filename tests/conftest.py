"""Shared fixtures: an offline fetcher pre-loaded with synthetic EDGAR and RSS responses,
in-process MCP servers, and a scripted LLM, so the whole pipeline runs without network,
API keys or model downloads."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from finresearch.config import Settings
from finresearch.edgar import ARCHIVE_URL, SUBMISSIONS_URL, TICKERS_URL, EdgarClient
from finresearch.fetch import HttpFetcher
from finresearch.mcp_client import NEWS_SERVER, SEC_SERVER
from finresearch.mcp_servers import market_news_server, sec_edgar_server
from finresearch.news import NewsClient
from finresearch.vectorstore import InMemoryVectorStore
from finresearch.verification import LexicalScorer
from tests.fixtures import data

FIXED_NOW = datetime(2026, 6, 10, tzinfo=UTC)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def fetcher(tmp_path: Path) -> HttpFetcher:
    f = HttpFetcher("Test User test@example.com", tmp_path / "cache", offline=True)
    f.put(TICKERS_URL, data.TICKERS_JSON)
    f.put(SUBMISSIONS_URL.format(cik=data.CIK), data.SUBMISSIONS_JSON)
    f.put(ARCHIVE_URL.format(cik=data.CIK, accession=data.K_ACCESSION.replace("-", ""), document=data.K_DOC), data.ten_k_html())
    f.put(ARCHIVE_URL.format(cik=data.CIK, accession=data.Q_ACCESSION.replace("-", ""), document=data.Q_DOC), data.ten_q_html())
    news = NewsClient(f)
    yahoo_url, google_url = (url for url, _ in news.feed_urls(data.TICKER, data.NAME, 30))
    f.put(yahoo_url, data.YAHOO_RSS)
    f.put(google_url, data.GOOGLE_RSS)
    return f


class FixedClockNewsClient(NewsClient):
    def company_news(self, ticker, company_name="", days=30, limit=15, now=None):
        return super().company_news(ticker, company_name, days, limit, now=now or FIXED_NOW)


@pytest.fixture
def mcp_servers(fetcher):
    """The real MCP servers, connected in-process and backed by the offline fixtures."""
    sec_edgar_server.configure(EdgarClient(fetcher))
    market_news_server.configure(FixedClockNewsClient(fetcher))
    yield {SEC_SERVER: sec_edgar_server.server, NEWS_SERVER: market_news_server.server}
    sec_edgar_server.configure(None)
    market_news_server.configure(None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        vector_backend="memory",
        verifier="lexical",
        entailment_threshold=0.6,
        min_relevance=0.0,
        offline=True,
        chunk_chars=600,
        chunk_overlap=100,
    )


class ScriptedLLM:
    """Deterministic stand-in for Claude.

    * Planner: returns a fixed three-part plan.
    * Analyst: writes one sentence per evidence item, copied from that evidence and cited.
      The first draft also contains one unsupported claim, so the revision loop runs;
      the revision drops it.
    """

    name = "scripted-llm"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def structured(self, system, user, schema):
        self.calls.append("plan")
        return schema.model_validate(
            {
                "rationale": "Cover supply-chain risk, financial results and recent news.",
                "sub_questions": [
                    {"question": "What supplier and manufacturing risks does Acme disclose?", "sources": ["10-K"], "sections": ["risk_factors"]},
                    {"question": "How did revenue and gross margin change in fiscal 2026?", "sources": ["10-K", "10-Q"], "sections": ["mdna"]},
                    {"question": "What recent news affects Acme's supply chain?", "sources": ["news"], "sections": []},
                ],
            }
        )

    async def text(self, system, user):
        revising = "Revision request" in user
        self.calls.append("revise" if revising else "draft")
        blocks = re.findall(r"^\[(S\d+)\] .*?\n(.+?)(?=\n\n\[S\d+\] |\Z)", user.split("Revision request")[0], re.S | re.M)
        lines = ["# Acme Robotics Inc. (ACME): supply chain and results", "", "## Key findings"]
        for source_id, text in blocks:
            first = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))[0].rstrip(".")
            lines.append(f"- {first} [{source_id}].")
        if not revising:
            lines.append("- Acme expects revenue to triple to $3 billion next year [S1].")
        lines += ["", "## Coverage gaps", "- None."]
        return "\n".join(lines)


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def scorer() -> LexicalScorer:
    return LexicalScorer()
