"""Agentic Financial Research Assistant.

A LangGraph multi-agent system that researches public companies from SEC filings
and market news (fetched through custom MCP servers), indexes them in ChromaDB,
writes cited research notes with Claude, and checks every claim with an NLI model.
"""

__version__ = "0.1.0"
