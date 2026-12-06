"""LangGraph wiring.

    START -> planner -> retrieval -> analyst -> verifier --(support rate OK or out of revisions)--> finalize -> END
                                        ^                  |
                                        +----- revise -----+
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    analyst_node,
    finalize_node,
    planner_node,
    retrieval_node,
    route_after_verification,
    verifier_node,
)
from .state import Deps, ResearchState


def build_graph(deps: Deps):
    """Compile the research workflow with its dependencies bound into each node."""

    async def planner(state: ResearchState):
        return await planner_node(state, deps)

    async def retrieval(state: ResearchState):
        return await retrieval_node(state, deps)

    async def analyst(state: ResearchState):
        return await analyst_node(state, deps)

    async def verifier(state: ResearchState):
        return await verifier_node(state, deps)

    async def finalize(state: ResearchState):
        return await finalize_node(state, deps)

    def route(state: ResearchState) -> str:
        return route_after_verification(state, deps)

    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner)
    graph.add_node("retrieval", retrieval)
    graph.add_node("analyst", analyst)
    graph.add_node("verifier", verifier)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retrieval")
    graph.add_edge("retrieval", "analyst")
    graph.add_edge("analyst", "verifier")
    graph.add_conditional_edges("verifier", route, {"revise": "analyst", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()
