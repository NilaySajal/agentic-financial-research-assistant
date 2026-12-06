"""The agents. Each node is a plain async function ``(state, deps) -> state update``,
so it can be unit-tested without LangGraph; ``graph.py`` wires them together."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import defaultdict
from typing import Any

from ..chunking import chunk_text
from ..mcp_client import NEWS_SERVER, SEC_SERVER, ToolError
from ..sections import SECTION_LABELS
from ..vectorstore import Record
from ..verification import split_claims, verify_claims
from .prompts import ANALYST_SYSTEM, ANALYST_USER, PLANNER_SYSTEM, PLANNER_USER, REVISION_USER
from .schemas import ResearchPlan, SubQuestion
from .state import Deps, ResearchState

logger = logging.getLogger(__name__)

FILING_FORMS = ("10-K", "10-Q")
FORM_SECTIONS = {"10-K": ("business", "risk_factors", "mdna"), "10-Q": ("risk_factors", "mdna")}
DEFAULT_SECTIONS = ("risk_factors", "mdna")
DISCLAIMER = "_Generated automatically from SEC filings and news coverage. Not investment advice._"


def _step(node: str, started: float, **detail: Any) -> dict[str, Any]:
    return {"node": node, "ms": int((time.perf_counter() - started) * 1000), "detail": detail}


def available_sources(state: ResearchState) -> list[str]:
    forms = [f for f in (state.get("forms") or list(FILING_FORMS)) if f in FILING_FORMS]
    return forms + (["news"] if state.get("include_news", True) else [])


# --------------------------------------------------------------------------- planner
def sanitize_plan(plan: ResearchPlan, available: list[str]) -> ResearchPlan:
    """Keep the plan inside what this run can actually fetch."""
    fallback = [s for s in available if s != "news"][:1] or available[:1]
    seen: set[str] = set()
    cleaned: list[SubQuestion] = []
    for sq in plan.sub_questions:
        key = " ".join(sq.question.lower().split())
        if key in seen:
            continue
        seen.add(key)
        sources = [s for s in dict.fromkeys(sq.sources) if s in available] or fallback
        sections = list(dict.fromkeys(sq.sections))
        if any(s in FILING_FORMS for s in sources) and not sections:
            sections = list(DEFAULT_SECTIONS)
        cleaned.append(SubQuestion(question=sq.question.strip(), sources=sources, sections=sections))
    return ResearchPlan(rationale=plan.rationale, sub_questions=cleaned[:5])


async def planner_node(state: ResearchState, deps: Deps) -> dict[str, Any]:
    started = time.perf_counter()
    available = available_sources(state)
    raw = await deps.llm.structured(
        PLANNER_SYSTEM,
        PLANNER_USER.format(ticker=state["ticker"], question=state["question"], available=", ".join(available)),
        ResearchPlan,
    )
    plan = sanitize_plan(raw, available)
    return {
        "plan": plan.model_dump(),
        "trace": [_step("planner", started, sub_questions=[sq.question for sq in plan.sub_questions])],
    }


# --------------------------------------------------------------------------- retrieval
def _needed_sections(plan: ResearchPlan, available: list[str]) -> dict[str, list[str]]:
    needs: dict[str, set[str]] = defaultdict(set)
    for sq in plan.sub_questions:
        for source in sq.sources:
            if source in FILING_FORMS and source in available:
                wanted = sq.sections or list(DEFAULT_SECTIONS)
                needs[source].update(s for s in wanted if s in FORM_SECTIONS[source])
    return {form: sorted(sections) for form, sections in needs.items() if sections}


async def _index_filings(state: ResearchState, deps: Deps, company: dict, needs: dict[str, list[str]]):
    """Fetch each needed section of the latest filing per form through MCP and index it."""
    ticker, settings = state["ticker"], deps.settings
    docs: list[tuple[str, str, str]] = []  # (doc_id, form, section)
    filings: list[dict] = []
    warnings: list[str] = []
    new_chunks = 0
    for form, sections in needs.items():
        try:
            listed = await deps.tools.call(SEC_SERVER, "list_filings", {"ticker": ticker, "form_type": form, "limit": 1})
        except ToolError as exc:
            warnings.append(f"Could not list {form} filings: {exc.message}")
            continue
        if not listed:
            warnings.append(f"No {form} filings found for {ticker}.")
            continue
        filing = listed[0]
        filings.append(filing)
        for section in sections:
            doc_id = f"{ticker}:{filing['accession']}:{section}"
            if not deps.store.has_document(doc_id):
                try:
                    result = await deps.tools.call(
                        SEC_SERVER,
                        "get_filing_section",
                        {
                            "ticker": ticker,
                            "accession": filing["accession"],
                            "section": section,
                            "max_chars": settings.max_section_chars,
                        },
                    )
                except ToolError as exc:
                    warnings.append(f"{form} {SECTION_LABELS[section]}: {exc.message}")
                    continue
                label = SECTION_LABELS[section]
                records = [
                    Record(
                        id=f"{doc_id}:{i}",
                        text=chunk,
                        metadata={
                            "doc_id": doc_id,
                            "ticker": ticker,
                            "company": company["name"],
                            "source_type": "filing",
                            "form": form,
                            "section": section,
                            "date": filing["filed"],
                            "url": filing["url"],
                            "title": f"{company['name']} {form} (filed {filing['filed']}) - {label}",
                        },
                    )
                    for i, chunk in enumerate(chunk_text(result["text"], settings.chunk_chars, settings.chunk_overlap))
                ]
                await asyncio.to_thread(deps.store.upsert, records)
                new_chunks += len(records)
            docs.append((doc_id, form, section))
    return docs, filings, warnings, new_chunks


async def _index_news(state: ResearchState, deps: Deps, company: dict):
    ticker, settings = state["ticker"], deps.settings
    try:
        items = await deps.tools.call(
            NEWS_SERVER,
            "get_company_news",
            {"ticker": ticker, "company_name": company["name"], "days": settings.news_days, "limit": settings.news_limit},
        )
    except ToolError as exc:
        return [], [f"News unavailable: {exc.message}"]
    records = []
    for item in items:
        digest = hashlib.sha1(item["url"].encode()).hexdigest()[:16]  # noqa: S324 - id only
        doc_id = f"{ticker}:news:{digest}"
        text = f"{item['title']}. {item.get('summary', '')}".strip()
        records.append(
            Record(
                id=f"{doc_id}:0",
                text=text,
                metadata={
                    "doc_id": doc_id,
                    "ticker": ticker,
                    "company": company["name"],
                    "source_type": "news",
                    "date": (item.get("published") or "")[:10],
                    "url": item["url"],
                    "publisher": item.get("publisher", ""),
                    "title": f"{item.get('publisher') or 'News'}: {item['title']}",
                },
            )
        )
    if records:
        await asyncio.to_thread(deps.store.upsert, records)
    return [r.metadata["doc_id"] for r in records], []


def select_evidence(per_question: list[list], max_evidence: int) -> list:
    """Round-robin across sub-questions so every sub-question gets its best evidence first."""
    chosen: dict[str, Any] = {}
    depth = max((len(hits) for hits in per_question), default=0)
    for rank in range(depth):
        for hits in per_question:
            if rank < len(hits) and hits[rank][0].id not in chosen:
                chosen[hits[rank][0].id] = hits[rank]
                if len(chosen) >= max_evidence:
                    return list(chosen.values())
    return list(chosen.values())


async def retrieval_node(state: ResearchState, deps: Deps) -> dict[str, Any]:
    started = time.perf_counter()
    settings = deps.settings
    ticker = state["ticker"]
    plan = ResearchPlan.model_validate(state["plan"])
    available = available_sources(state)

    company = await deps.tools.call(SEC_SERVER, "resolve_company", {"ticker": ticker})
    needs = _needed_sections(plan, available)
    filing_docs, filings, warnings, new_chunks = await _index_filings(state, deps, company, needs)

    news_doc_ids: list[str] = []
    if "news" in available and any("news" in sq.sources for sq in plan.sub_questions):
        news_doc_ids, news_warnings = await _index_news(state, deps, company)
        warnings += news_warnings

    per_question: list[list] = []
    gaps: list[str] = []
    for sq in plan.sub_questions:
        doc_ids: list[str] = []
        sections = sq.sections or list(DEFAULT_SECTIONS)
        doc_ids += [d for d, form, section in filing_docs if form in sq.sources and section in sections]
        if "news" in sq.sources:
            doc_ids += news_doc_ids
        hits = []
        if doc_ids:
            found = await asyncio.to_thread(
                deps.store.query, sq.question, settings.top_k, {"ticker": ticker, "doc_id": {"$in": doc_ids}}
            )
            hits = [(h, sq.question) for h in found if h.score >= settings.min_relevance]
        if not hits:
            gaps.append(sq.question)
        per_question.append(hits)

    evidence = []
    for n, (hit, sub_question) in enumerate(select_evidence(per_question, settings.max_evidence), start=1):
        meta = hit.metadata
        evidence.append(
            {
                "id": f"S{n}",
                "chunk_id": hit.id,
                "text": hit.text,
                "title": str(meta.get("title", "")),
                "url": str(meta.get("url", "")),
                "source_type": str(meta.get("source_type", "")),
                "form": str(meta.get("form", "")),
                "section": str(meta.get("section", "")),
                "date": str(meta.get("date", "")),
                "score": round(hit.score, 4),
                "sub_question": sub_question,
            }
        )

    return {
        "company": company,
        "filings": filings,
        "evidence": evidence,
        "coverage_gaps": gaps,
        "warnings": warnings,
        "trace": [
            _step(
                "retrieval",
                started,
                filings=[f"{f['form']} {f['filed']}" for f in filings],
                new_chunks_indexed=new_chunks,
                news_items=len(news_doc_ids),
                evidence=len(evidence),
                gaps=len(gaps),
            )
        ],
    }


# --------------------------------------------------------------------------- analyst
def _evidence_block(evidence: list[dict]) -> str:
    return "\n\n".join(f"[{e['id']}] {e['title']} ({e['date'] or 'undated'})\n{e['text']}" for e in evidence)


def _no_evidence_note(state: ResearchState) -> str:
    company = state.get("company", {}).get("name", state["ticker"])
    gaps = "\n".join(f"- {g}" for g in state.get("coverage_gaps", [])) or "- All sub-questions."
    return (
        f"# {company} ({state['ticker']}): insufficient evidence\n\n## Coverage gaps\n"
        "- The filings and news retrieved for this request did not contain evidence that answers the question.\n"
        f"{gaps}\n"
    )


async def analyst_node(state: ResearchState, deps: Deps) -> dict[str, Any]:
    started = time.perf_counter()
    evidence = state.get("evidence", [])
    revising = bool(state.get("verification"))
    revisions = state.get("revisions", 0) + (1 if revising else 0)
    if not evidence:
        return {"draft": _no_evidence_note(state), "revisions": revisions, "trace": [_step("analyst", started, skipped="no evidence")]}

    plan = ResearchPlan.model_validate(state["plan"])
    user = ANALYST_USER.format(
        company=state["company"]["name"],
        ticker=state["ticker"],
        question=state["question"],
        sub_questions="\n".join(f"- {sq.question}" for sq in plan.sub_questions),
        gaps="; ".join(state.get("coverage_gaps", [])) or "none",
        evidence=_evidence_block(evidence),
    )
    if revising:
        flagged = [c for c in state["verification"]["claims"] if c["status"] != "supported"]
        user += REVISION_USER.format(
            draft=state["draft"],
            flagged="\n".join(
                f'- "{c["text"]}" (cited: {", ".join(c["citations"]) or "nothing"}; {c["status"]})' for c in flagged
            ),
        )
    draft = await deps.llm.text(ANALYST_SYSTEM, user)
    return {
        "draft": draft,
        "revisions": revisions,
        "trace": [_step("analyst", started, revision=revising, chars=len(draft))],
    }


# --------------------------------------------------------------------------- verifier
async def verifier_node(state: ResearchState, deps: Deps) -> dict[str, Any]:
    started = time.perf_counter()
    claims = split_claims(state["draft"])
    evidence = {e["id"]: e["text"] for e in state.get("evidence", [])}
    report = await asyncio.to_thread(
        verify_claims, claims, evidence, deps.scorer, deps.settings.entailment_threshold
    )
    summary = report.to_dict()
    return {
        "verification": summary,
        "trace": [
            _step(
                "verifier",
                started,
                claims=report.total,
                support_rate=summary["support_rate"],
                flagged=len(report.flagged),
            )
        ],
    }


def route_after_verification(state: ResearchState, deps: Deps) -> str:
    if not state.get("evidence"):
        return "finalize"  # nothing to revise against
    report = state.get("verification") or {}
    needs_work = report.get("total_claims", 0) > 0 and report.get("support_rate", 1.0) < deps.settings.min_support_rate
    if needs_work and state.get("revisions", 0) < deps.settings.max_revisions:
        return "revise"
    return "finalize"


# --------------------------------------------------------------------------- finalize
async def finalize_node(state: ResearchState, deps: Deps) -> dict[str, Any]:
    started = time.perf_counter()
    report = state.get("verification") or {}
    cited = {c for claim in report.get("claims", []) for c in claim["citations"]}
    sources = [{**e, "cited": e["id"] in cited} for e in state.get("evidence", [])]

    lines = [state["draft"].strip(), "", "## Sources"]
    for s in sources:
        if s["cited"]:
            link = f"[{s['title']}]({s['url']})" if s["url"] else s["title"]
            lines.append(f"- [{s['id']}] {link}")
    flagged = [c for c in report.get("claims", []) if c["status"] != "supported"]
    lines += [
        "",
        "## Verification",
        f"{report.get('supported', 0)} of {report.get('total_claims', 0)} claims were confirmed against their "
        f"cited sources ({report.get('verifier', 'n/a')} check, threshold {report.get('threshold', 0)}).",
    ]
    lines += [f'- Not confirmed ({c["status"]}): "{c["text"]}"' for c in flagged]
    lines += ["", DISCLAIMER]
    return {"report": "\n".join(lines).strip() + "\n", "sources": sources, "trace": [_step("finalize", started)]}
