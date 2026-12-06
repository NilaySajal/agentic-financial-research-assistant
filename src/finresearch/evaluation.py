"""Evaluation harness: run a fixed question set and report grounding metrics.

Metrics per question
* support_rate       share of claims the verifier confirmed against their cited source
* citation_coverage  share of claims that carry a citation at all
* revisions          how often the analyst had to rewrite
* gaps               sub-questions with no evidence
* latency            end-to-end seconds
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from .agents.schemas import ResearchRequest
from .config import Settings
from .mcp_client import ToolError


def load_questions(path: str | Path) -> list[ResearchRequest]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [ResearchRequest.model_validate(row) for row in rows]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]

    def mean(key: str) -> float:
        return round(statistics.fmean(r[key] for r in ok), 4) if ok else 0.0

    total_claims = sum(r["claims"] for r in ok)
    supported = sum(r["supported"] for r in ok)
    return {
        "questions": len(rows),
        "completed": len(ok),
        "claims": total_claims,
        "claim_support_rate": round(supported / total_claims, 4) if total_claims else 0.0,
        "mean_question_support_rate": mean("support_rate"),
        "mean_citation_coverage": mean("citation_coverage"),
        "revision_rate": round(sum(r["revisions"] > 0 for r in ok) / len(ok), 4) if ok else 0.0,
        "mean_latency_s": mean("latency_s"),
        "p95_latency_s": round(sorted(r["latency_s"] for r in ok)[int(0.95 * (len(ok) - 1))], 2) if ok else 0.0,
    }


def to_markdown(summary: dict, rows: list[dict], model: str) -> str:
    lines = [
        f"# Evaluation results ({datetime.now(UTC):%Y-%m-%d})",
        "",
        f"Model: `{model}` · questions: {summary['questions']} · completed: {summary['completed']}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Claims checked | {summary['claims']} |",
        f"| Claims confirmed by NLI (all claims) | {summary['claim_support_rate']:.1%} |",
        f"| Mean per-question support rate | {summary['mean_question_support_rate']:.1%} |",
        f"| Mean citation coverage | {summary['mean_citation_coverage']:.1%} |",
        f"| Questions needing a revision | {summary['revision_rate']:.1%} |",
        f"| Mean / p95 latency | {summary['mean_latency_s']} s / {summary['p95_latency_s']} s |",
        "",
        "| Ticker | Question | Support | Coverage | Revisions | Gaps | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['ticker']} | {r['question'][:60]} | error: {r['error'][:60]} | | | | |")
        else:
            lines.append(
                f"| {r['ticker']} | {r['question'][:60]} | {r['support_rate']:.0%} | {r['citation_coverage']:.0%} "
                f"| {r['revisions']} | {r['gaps']} | {r['latency_s']} |"
            )
    return "\n".join(lines) + "\n"


async def run_evaluation(questions_path: str, out_dir: str, limit: int | None = None, service=None) -> int:
    from .service import open_service

    requests = load_questions(questions_path)[:limit]
    rows: list[dict] = []

    async def run_all(svc) -> None:
        for i, request in enumerate(requests, start=1):
            started = time.perf_counter()
            try:
                result = await svc.run(request)
            except (ToolError, RuntimeError, ValueError) as exc:
                rows.append({"ticker": request.ticker, "question": request.question, "error": str(exc)})
                print(f"[{i}/{len(requests)}] {request.ticker}: ERROR {exc}")
                continue
            v = result.verification
            rows.append(
                {
                    "ticker": request.ticker,
                    "question": request.question,
                    "claims": v.total_claims,
                    "supported": v.supported,
                    "support_rate": v.support_rate,
                    "citation_coverage": v.citation_coverage,
                    "revisions": result.revisions,
                    "gaps": len(result.coverage_gaps),
                    "latency_s": round(time.perf_counter() - started, 2),
                }
            )
            print(f"[{i}/{len(requests)}] {request.ticker}: support {v.support_rate:.0%} ({v.supported}/{v.total_claims})")

    if service is not None:
        await run_all(service)
        model = service.deps.llm.name
    else:
        async with open_service(Settings.from_env()) as svc:
            await run_all(svc)
            model = svc.deps.llm.name

    summary = summarize(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (out / f"results-{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    (out / "latest.md").write_text(to_markdown(summary, rows, model))
    print(json.dumps(summary, indent=2))
    return 0 if summary["completed"] else 1
