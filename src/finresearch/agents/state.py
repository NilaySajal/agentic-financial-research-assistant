"""Shared state passed between LangGraph nodes."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from ..config import Settings
from ..llm import LLM
from ..mcp_client import MCPToolbox
from ..vectorstore import VectorStore
from ..verification import EntailmentScorer


class ResearchState(TypedDict, total=False):
    # inputs
    ticker: str
    question: str
    include_news: bool
    forms: list[str]
    # planner
    plan: dict[str, Any]
    # retrieval
    company: dict[str, Any]
    filings: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    coverage_gaps: list[str]
    # analyst / verifier
    draft: str
    verification: dict[str, Any]
    revisions: int
    report: str
    sources: list[dict[str, Any]]
    # bookkeeping (appended by every node)
    trace: Annotated[list[dict[str, Any]], operator.add]
    warnings: Annotated[list[str], operator.add]


@dataclass
class Deps:
    """Everything the nodes need, injected once when the graph is built."""

    settings: Settings
    llm: LLM
    tools: MCPToolbox
    store: VectorStore
    scorer: EntailmentScorer
