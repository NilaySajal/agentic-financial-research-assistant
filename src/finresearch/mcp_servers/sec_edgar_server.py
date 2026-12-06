"""MCP server: SEC EDGAR filings.

Run:  python -m finresearch.mcp_servers.sec_edgar_server
Tools return JSON strings so every MCP client can parse them the same way.
"""

from __future__ import annotations

import json
import logging

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..config import Settings
from ..edgar import EdgarClient, EdgarError
from ..fetch import FetchError, HttpFetcher

logger = logging.getLogger(__name__)

server = MCPServer(
    "sec-edgar",
    instructions=(
        "Look up US public companies and read their latest 10-K and 10-Q filings from SEC EDGAR. "
        "Call resolve_company first, then list_filings, then get_filing_section with an accession number."
    ),
)

_client: EdgarClient | None = None


def configure(client: EdgarClient | None) -> None:
    """Inject a client (used by tests and by in-process embedding)."""
    global _client
    _client = client


def get_client() -> EdgarClient:
    global _client
    if _client is None:
        settings = Settings.from_env()
        fetcher = HttpFetcher(settings.sec_user_agent, settings.cache_dir, offline=settings.offline)
        _client = EdgarClient(fetcher)
    return _client


async def _run(fn):
    """Run blocking client code in a thread; expected failures go back to the caller as tool errors."""
    try:
        return await anyio.to_thread.run_sync(fn)
    except (EdgarError, FetchError) as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
async def resolve_company(ticker: str) -> str:
    """Resolve a stock ticker (e.g. "AAPL") to the company's legal name and SEC CIK number."""
    company = await _run(lambda: get_client().resolve(ticker))
    return json.dumps(company.to_dict())


@server.tool()
async def list_filings(ticker: str, form_type: str = "10-K", limit: int = 3) -> str:
    """List the most recent filings of one form type ("10-K" annual or "10-Q" quarterly), newest first.

    Returns accession numbers, filing dates and document URLs.
    """
    filings = await _run(lambda: get_client().filings(ticker, form_type, min(limit, 20)))
    return json.dumps([f.to_dict() for f in filings])


@server.tool()
async def get_filing_section(ticker: str, accession: str, section: str, max_chars: int = 60_000) -> str:
    """Return the plain-text body of one section of a filing.

    section: "business" (10-K only), "risk_factors" or "mdna" (Management's Discussion and Analysis).
    accession: an accession number from list_filings, e.g. "0000320193-25-000079".
    """
    result = await _run(lambda: get_client().section(ticker, accession, section, max_chars=min(max_chars, 200_000)))
    return json.dumps(result)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    server.run("stdio")


if __name__ == "__main__":
    main()
