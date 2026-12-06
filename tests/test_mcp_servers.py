"""The MCP servers, exercised through a real MCP client session (in-process transport)."""

import pytest

from finresearch.mcp_client import NEWS_SERVER, SEC_SERVER, MCPToolbox, ToolError
from tests.fixtures import data

pytestmark = pytest.mark.anyio


async def test_tools_are_listed(mcp_servers):
    async with MCPToolbox(mcp_servers) as tools:
        listed = await tools.list_tools()
    assert listed[SEC_SERVER] == ["get_filing_section", "list_filings", "resolve_company"]
    assert listed[NEWS_SERVER] == ["get_company_news"]


async def test_filing_workflow_over_mcp(mcp_servers):
    async with MCPToolbox(mcp_servers) as tools:
        company = await tools.call(SEC_SERVER, "resolve_company", {"ticker": "acme"})
        filings = await tools.call(SEC_SERVER, "list_filings", {"ticker": "ACME", "form_type": "10-K", "limit": 1})
        section = await tools.call(
            SEC_SERVER,
            "get_filing_section",
            {"ticker": "ACME", "accession": filings[0]["accession"], "section": "risk_factors"},
        )
    assert company == {"ticker": "ACME", "cik": data.CIK, "name": data.NAME}
    assert filings[0]["accession"] == data.K_ACCESSION
    assert section["section_label"] == "Risk Factors"
    assert "contract manufacturers in Taiwan" in section["text"]


async def test_tool_errors_carry_the_reason(mcp_servers):
    async with MCPToolbox(mcp_servers) as tools:
        with pytest.raises(ToolError, match="Unknown ticker: ZZZZ"):
            await tools.call(SEC_SERVER, "resolve_company", {"ticker": "ZZZZ"})
        with pytest.raises(ToolError, match="not available for 10-Q"):
            await tools.call(
                SEC_SERVER, "get_filing_section", {"ticker": "ACME", "accession": data.Q_ACCESSION, "section": "business"}
            )


async def test_news_tool(mcp_servers):
    async with MCPToolbox(mcp_servers) as tools:
        items = await tools.call(NEWS_SERVER, "get_company_news", {"ticker": "ACME", "company_name": data.NAME})
    assert len(items) == 2
    assert items[0]["publisher"] == "Bloomberg"
