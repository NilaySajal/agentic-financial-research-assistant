"""Agent nodes end to end (offline): planner -> retrieval over MCP -> analyst -> verifier -> revision -> finalize.

The nodes are driven by hand here so this test runs without LangGraph installed;
test_graph.py runs the same flow through the compiled LangGraph graph.
"""

from dataclasses import replace

import pytest

from finresearch.agents.nodes import (
    analyst_node,
    finalize_node,
    planner_node,
    retrieval_node,
    route_after_verification,
    sanitize_plan,
    select_evidence,
    verifier_node,
)
from finresearch.agents.schemas import ResearchPlan
from finresearch.agents.state import Deps
from finresearch.mcp_client import MCPToolbox, ToolError
from finresearch.vectorstore import Hit

pytestmark = pytest.mark.anyio

APPEND_KEYS = {"trace", "warnings"}


def apply(state: dict, update: dict) -> dict:
    for key, value in update.items():
        state[key] = state.get(key, []) + value if key in APPEND_KEYS else value
    return state


def initial_state(**overrides):
    state = {
        "ticker": "ACME",
        "question": "How exposed is Acme to supply-chain problems, and how are results holding up?",
        "include_news": True,
        "forms": ["10-K", "10-Q"],
        "revisions": 0,
        "trace": [],
        "warnings": [],
    }
    state.update(overrides)
    return state


async def run_flow(deps: Deps, state: dict) -> dict:
    for node in (planner_node, retrieval_node, analyst_node, verifier_node):
        apply(state, await node(state, deps))
    while route_after_verification(state, deps) == "revise":
        apply(state, await analyst_node(state, deps))
        apply(state, await verifier_node(state, deps))
    return apply(state, await finalize_node(state, deps))


async def test_full_flow_with_revision(mcp_servers, settings, llm, store, scorer):
    settings = replace(settings, min_support_rate=0.95)
    async with MCPToolbox(mcp_servers) as tools:
        state = await run_flow(Deps(settings, llm, tools, store, scorer), initial_state())

    assert len(state["plan"]["sub_questions"]) == 3
    assert state["company"]["name"] == "Acme Robotics Inc."
    kinds = {e["source_type"] for e in state["evidence"]}
    assert kinds == {"filing", "news"}
    assert [e["id"] for e in state["evidence"]] == [f"S{i}" for i in range(1, len(state["evidence"]) + 1)]

    # first draft had one fabricated claim -> verifier failed it -> one revision fixed it
    assert llm.calls == ["plan", "draft", "revise"]
    assert state["revisions"] == 1
    assert state["verification"]["unsupported"] == 0
    assert state["verification"]["support_rate"] == 1.0

    report = state["report"]
    assert "## Sources" in report and "## Verification" in report and "Not investment advice" in report
    assert [t["node"] for t in state["trace"]] == ["planner", "retrieval", "analyst", "verifier", "analyst", "verifier", "finalize"]
    # 10-Q risk factors only says "no material changes": reported as a warning, not a crash
    assert all("10-K" not in w for w in state["warnings"])


async def test_second_run_reuses_indexed_filings(mcp_servers, settings, llm, store, scorer):
    async with MCPToolbox(mcp_servers) as tools:
        deps = Deps(settings, llm, tools, store, scorer)
        first = await run_flow(deps, initial_state())
        count = store.count()
        second = await run_flow(deps, initial_state())
    assert store.count() == count
    retrieval_steps = [t for t in second["trace"] if t["node"] == "retrieval"]
    assert retrieval_steps[0]["detail"]["new_chunks_indexed"] == 0
    assert first["trace"][1]["detail"]["new_chunks_indexed"] > 0


async def test_news_disabled_keeps_plan_inside_available_sources(mcp_servers, settings, llm, store, scorer):
    async with MCPToolbox(mcp_servers) as tools:
        state = await run_flow(Deps(settings, llm, tools, store, scorer), initial_state(include_news=False, forms=["10-K"]))
    for sq in state["plan"]["sub_questions"]:
        assert set(sq["sources"]) <= {"10-K"}
    assert {e["source_type"] for e in state["evidence"]} == {"filing"}


async def test_unknown_ticker_raises_tool_error(mcp_servers, settings, llm, store, scorer):
    async with MCPToolbox(mcp_servers) as tools:
        deps = Deps(settings, llm, tools, store, scorer)
        state = apply(initial_state(ticker="ZZZZ"), await planner_node(initial_state(ticker="ZZZZ"), deps))
        with pytest.raises(ToolError, match="Unknown ticker"):
            await retrieval_node(state, deps)


def test_sanitize_plan_defaults_and_dedupes():
    plan = ResearchPlan.model_validate(
        {
            "sub_questions": [
                {"question": "What are the risks?", "sources": ["10-K", "news"], "sections": []},
                {"question": "what are the  risks?", "sources": ["10-K"], "sections": ["mdna"]},
                {"question": "Recent news?", "sources": ["news"], "sections": []},
            ]
        }
    )
    cleaned = sanitize_plan(plan, ["10-K"])
    assert len(cleaned.sub_questions) == 2
    assert cleaned.sub_questions[0].sources == ["10-K"]
    assert cleaned.sub_questions[0].sections == ["risk_factors", "mdna"]
    assert cleaned.sub_questions[1].sources == ["10-K"]  # news unavailable -> falls back to filings


def test_select_evidence_round_robin():
    def hits(prefix, n):
        return [(Hit(f"{prefix}{i}", "t", {}, 1 - i / 10), prefix) for i in range(n)]

    chosen = select_evidence([hits("a", 4), hits("b", 4), hits("c", 1)], max_evidence=5)
    assert [h.id for h, _ in chosen] == ["a0", "b0", "c0", "a1", "b1"]


async def test_no_evidence_finalizes_without_revision(settings, llm, store, scorer):
    deps = Deps(settings, llm, None, store, scorer)
    state = initial_state(plan={"sub_questions": [{"question": "Anything?", "sources": ["10-K"], "sections": ["mdna"]}]})
    state.update(company={"name": "Acme Robotics Inc."}, evidence=[], coverage_gaps=["Anything?"])
    apply(state, await analyst_node(state, deps))
    apply(state, await verifier_node(state, deps))
    assert state["verification"]["total_claims"] == 0
    assert route_after_verification(state, deps) == "finalize"
    assert llm.calls == []  # no LLM call without evidence
