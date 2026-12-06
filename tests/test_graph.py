"""The compiled LangGraph workflow and the FastAPI app (skipped if those packages are not installed)."""

import pytest

from finresearch.agents.schemas import ResearchRequest
from finresearch.service import open_service

pytestmark = pytest.mark.anyio


async def test_graph_end_to_end(mcp_servers, settings, llm, store, scorer):
    pytest.importorskip("langgraph")
    from dataclasses import replace

    settings = replace(settings, min_support_rate=0.95)
    async with open_service(settings, servers=mcp_servers, llm=llm, store=store, scorer=scorer) as service:
        result = await service.run(ResearchRequest(ticker="acme", question="How exposed is Acme to supply-chain risk?"))
    assert result.ticker == "ACME" and result.company == "Acme Robotics Inc."
    assert result.revisions == 1
    assert result.verification.support_rate == 1.0
    assert any(s.cited for s in result.sources)
    assert [t.node for t in result.trace][-1] == "finalize"


async def test_api_research_endpoint(mcp_servers, settings, llm, store, scorer):
    pytest.importorskip("langgraph")
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from finresearch.api.main import create_app

    app = create_app(
        lambda: open_service(settings, servers=mcp_servers, llm=llm, store=store, scorer=scorer)
    )
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            ok = await client.post("/research", json={"ticker": "ACME", "question": "What are Acme's main risks?"})
            missing = await client.post("/research", json={"ticker": "ZZZZ", "question": "What are the risks?"})
            invalid = await client.post("/research", json={"ticker": "A$", "question": "x"})
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert ok.status_code == 200 and ok.json()["report_markdown"].startswith("# Acme")
    assert missing.status_code == 404
    assert invalid.status_code == 422
