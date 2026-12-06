"""Command line interface.

    finresearch research AAPL "What are the main risks to Apple's margins?"
    finresearch tools                     # list the MCP servers' tools
    finresearch eval --limit 5            # run the evaluation set
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .agents.schemas import ResearchRequest
from .config import Settings
from .mcp_client import MCPToolbox, stdio_servers


async def _research(args: argparse.Namespace) -> int:
    from .service import open_service

    request = ResearchRequest(
        ticker=args.ticker,
        question=args.question,
        include_news=not args.no_news,
        forms=args.forms,
    )
    async with open_service(Settings.from_env()) as service:
        result = await service.run(request)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(result.report_markdown)
        v = result.verification
        print(
            f"\n[{v.supported}/{v.total_claims} claims confirmed, {result.revisions} revision(s), {result.elapsed_s}s]",
            file=sys.stderr,
        )
    return 0


async def _tools(_: argparse.Namespace) -> int:
    Settings.from_env()  # loads .env so the servers inherit it
    async with MCPToolbox(stdio_servers()) as toolbox:
        print(json.dumps(await toolbox.list_tools(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finresearch", description="Agentic Financial Research Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    research = sub.add_parser("research", help="Write a verified research note")
    research.add_argument("ticker")
    research.add_argument("question")
    research.add_argument("--no-news", action="store_true", help="Use filings only")
    research.add_argument("--forms", nargs="+", default=["10-K", "10-Q"], choices=["10-K", "10-Q"])
    research.add_argument("--json", action="store_true", help="Print the full JSON result")

    sub.add_parser("tools", help="List the MCP tools the agents can call")

    evaluate = sub.add_parser("eval", help="Run the evaluation set")
    evaluate.add_argument("--questions", default="eval/questions.jsonl")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--out", default="eval/results")

    args = parser.parse_args(argv)
    if args.command == "research":
        return asyncio.run(_research(args))
    if args.command == "tools":
        return asyncio.run(_tools(args))
    from .evaluation import run_evaluation

    return asyncio.run(run_evaluation(args.questions, args.out, args.limit))


if __name__ == "__main__":
    raise SystemExit(main())
