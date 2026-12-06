"""MCP server: recent company news.

Run:  python -m finresearch.mcp_servers.market_news_server
"""

from __future__ import annotations

import json

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..config import Settings
from ..fetch import FetchError, HttpFetcher
from ..news import NewsClient

server = MCPServer(
    "market-news",
    instructions="Fetch recent news headlines and summaries about a public company.",
)

_client: NewsClient | None = None


def configure(client: NewsClient | None) -> None:
    global _client
    _client = client


def get_client() -> NewsClient:
    global _client
    if _client is None:
        settings = Settings.from_env()
        fetcher = HttpFetcher(settings.sec_user_agent, settings.cache_dir, offline=settings.offline)
        _client = NewsClient(fetcher)
    return _client


@server.tool()
async def get_company_news(ticker: str, company_name: str = "", days: int = 30, limit: int = 15) -> str:
    """Return recent news items (title, url, published date, publisher, summary) about a company, newest first.

    Passing the company's legal name in company_name improves recall.
    """
    days = max(1, min(days, 365))
    limit = max(1, min(limit, 50))
    try:
        items = await anyio.to_thread.run_sync(lambda: get_client().company_news(ticker, company_name, days, limit))
    except FetchError as exc:
        raise ToolError(str(exc)) from exc
    return json.dumps([item.to_dict() for item in items])


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
