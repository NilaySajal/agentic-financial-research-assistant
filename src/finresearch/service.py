"""One entry point used by the API, the CLI and the evaluation harness."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from .agents.schemas import (
    ResearchPlan,
    ResearchRequest,
    ResearchResult,
    SourceOut,
    TraceStep,
    VerificationOut,
)
from .agents.state import Deps
from .config import Settings
from .llm import LLM, build_llm
from .mcp_client import MCPToolbox, stdio_servers
from .vectorstore import VectorStore, build_vector_store
from .verification import EntailmentScorer, build_scorer


class ResearchService:
    def __init__(self, deps: Deps) -> None:
        self.deps = deps
        self._graph = None
        self._slots = asyncio.Semaphore(deps.settings.max_concurrent_runs)

    @property
    def graph(self):
        if self._graph is None:
            from .agents.graph import build_graph  # imported lazily: LangGraph is heavy

            self._graph = build_graph(self.deps)
        return self._graph

    async def run(self, request: ResearchRequest) -> ResearchResult:
        initial: dict[str, Any] = {
            "ticker": request.ticker,
            "question": request.question,
            "include_news": request.include_news,
            "forms": list(request.forms),
            "revisions": 0,
            "trace": [],
            "warnings": [],
        }
        async with self._slots:
            started = time.perf_counter()
            state = await self.graph.ainvoke(initial)
            elapsed = time.perf_counter() - started
        return to_result(state, request, elapsed, getattr(self.deps.llm, "name", "unknown"))


def to_result(state: dict[str, Any], request: ResearchRequest, elapsed: float, model: str) -> ResearchResult:
    return ResearchResult(
        ticker=request.ticker,
        company=state.get("company", {}).get("name", request.ticker),
        question=request.question,
        plan=ResearchPlan.model_validate(state["plan"]),
        report_markdown=state.get("report", state.get("draft", "")),
        sources=[
            SourceOut(
                id=s["id"],
                title=s["title"],
                url=s["url"],
                source_type=s["source_type"],
                form=s.get("form", ""),
                section=s.get("section", ""),
                date=s.get("date", ""),
                score=s.get("score", 0.0),
                cited=s.get("cited", False),
                excerpt=s["text"][:400],
            )
            for s in state.get("sources", [])
        ],
        verification=VerificationOut.model_validate(state["verification"]),
        revisions=state.get("revisions", 0),
        coverage_gaps=state.get("coverage_gaps", []),
        warnings=state.get("warnings", []),
        trace=[TraceStep.model_validate(t) for t in state.get("trace", [])],
        elapsed_s=round(elapsed, 2),
        model=model,
    )


@asynccontextmanager
async def open_service(
    settings: Settings | None = None,
    *,
    servers: dict[str, Any] | None = None,
    llm: LLM | None = None,
    store: VectorStore | None = None,
    scorer: EntailmentScorer | None = None,
) -> AsyncIterator[ResearchService]:
    """Start the MCP servers, build the agents' dependencies and yield a ready service.

    Every dependency can be overridden (tests pass in-process MCP servers, a fake LLM,
    an in-memory store and the lexical scorer).
    """
    settings = settings or Settings.from_env()
    llm = llm or build_llm(settings)
    store = store or build_vector_store(settings)
    scorer = scorer or build_scorer(settings)
    async with MCPToolbox(servers or stdio_servers()) as tools:
        yield ResearchService(Deps(settings=settings, llm=llm, tools=tools, store=store, scorer=scorer))
