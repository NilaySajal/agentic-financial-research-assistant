"""FastAPI service.

Run:  uvicorn finresearch.api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI, HTTPException

from .. import __version__
from ..agents.schemas import ResearchRequest, ResearchResult
from ..mcp_client import ToolError
from ..service import ResearchService, open_service

logger = logging.getLogger("finresearch.api")

ServiceFactory = Callable[[], AbstractAsyncContextManager[ResearchService]]


def create_app(service_factory: ServiceFactory = open_service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with service_factory() as service:
            app.state.service = service
            # Load the NLI model once at startup instead of on the first request.
            scorer = service.deps.scorer
            await asyncio.to_thread(scorer.entailment_scores, [("Revenue grew.", "Revenue grew.")])
            logger.info("Research service ready (model=%s, verifier=%s)", service.deps.llm.name, scorer.name)
            yield

    app = FastAPI(
        title="Agentic Financial Research Assistant",
        version=__version__,
        description="Multi-agent research notes on US public companies from SEC filings and news, "
        "with every claim checked against its cited source.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict:
        service: ResearchService = app.state.service
        tools = await service.deps.tools.list_tools()
        return {
            "status": "ok",
            "version": __version__,
            "model": service.deps.llm.name,
            "verifier": service.deps.scorer.name,
            "indexed_chunks": await asyncio.to_thread(service.deps.store.count),
            "mcp_tools": tools,
        }

    @app.post("/research", response_model=ResearchResult)
    async def research(request: ResearchRequest) -> ResearchResult:
        service: ResearchService = app.state.service
        try:
            return await service.run(request)
        except ToolError as exc:
            if "Unknown ticker" in exc.message:
                raise HTTPException(status_code=404, detail=exc.message) from exc
            logger.exception("Tool failure")
            raise HTTPException(status_code=502, detail=f"Data source error: {exc.message}") from exc

    return app


app = create_app()
