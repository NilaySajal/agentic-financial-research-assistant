"""Custom MCP servers that expose financial data sources as tools.

* ``sec_edgar_server`` - company lookup, filing lists and filing sections from SEC EDGAR
* ``market_news_server`` - recent company news from RSS feeds

Both run over stdio, so any MCP client (this project's agents, Claude Desktop,
MCP Inspector) can launch and use them.
"""
