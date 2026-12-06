# Agentic Financial Research Assistant

A multi-agent system that writes **cited, fact-checked research notes** on US public companies.
Ask a question about a ticker; LangGraph agents plan the research, pull the latest **SEC 10-K / 10-Q
filings and market news through custom MCP servers**, index them in **ChromaDB**, draft a note with
**Claude**, and then check every sentence against the source it cites with an **NLI model**. Claims
that fail are sent back to the analyst agent for one revision before the note is returned.

```
$ finresearch research NVDA "How dependent is NVIDIA on data center revenue, and what supply constraints does it disclose?"
```

## Why this project

LLM research assistants are fluent but hard to trust: a single invented figure makes the whole note
useless. This project treats grounding as an engineering problem:

- **Data access through MCP.** SEC EDGAR and news feeds are wrapped as Model Context Protocol servers,
  so the same tools work for these agents, for Claude Desktop, or for any other MCP client.
- **Retrieval scoped to the request.** Only the filing sections the planner asked for are fetched,
  chunked and embedded; each sub-question searches only those documents.
- **Claim-level verification.** Every sentence must cite `[S#]` evidence. A cross-encoder NLI model
  scores whether the cited text entails the sentence. The support rate drives a revision loop and is
  reported with the note.

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI / CLI] --> API[FastAPI]
    API --> G

    subgraph G[LangGraph workflow]
        P[Planner agent<br/>Claude, structured output] --> R[Retrieval agent]
        R --> A[Analyst agent<br/>Claude, cited draft]
        A --> V[Verifier agent<br/>NLI cross-encoder]
        V -- support rate below target --> A
        V -- OK or out of revisions --> F[Finalize<br/>sources + verification]
    end

    R <-- MCP stdio --> S1[sec-edgar MCP server<br/>resolve_company · list_filings · get_filing_section]
    R <-- MCP stdio --> S2[market-news MCP server<br/>get_company_news]
    R <--> C[(ChromaDB<br/>MiniLM embeddings)]
    S1 --> E[SEC EDGAR APIs]
    S2 --> N[Yahoo Finance + Google News RSS]
```

| Agent | What it does |
| --- | --- |
| **Planner** | Splits the question into 2-5 sub-questions and picks sources (10-K, 10-Q, news) and filing sections (Business, Risk Factors, MD&A) for each. Output is a validated Pydantic plan. |
| **Retrieval** | Calls the MCP servers: resolves the ticker, finds the latest filings, pulls only the needed sections and recent news, chunks and upserts them into ChromaDB (skipping documents already indexed), then runs a semantic search per sub-question and picks evidence round-robin so every sub-question is covered. Sub-questions with no evidence are recorded as coverage gaps. |
| **Analyst** | Writes the note from numbered evidence only, citing `[S#]` in every factual sentence, and lists coverage gaps instead of guessing. On revision it receives the claims that failed. |
| **Verifier** | Splits the draft into claims, scores each against the evidence it cites with `cross-encoder/nli-deberta-v3-base`, and labels it supported, unsupported, uncited or invalid citation. |
| **Finalize** | Appends the cited sources with links and a verification summary listing any claim that was not confirmed. |

## Quick start

Requirements: Python 3.11+, an [Anthropic API key](https://console.anthropic.com/), and an email
address for the SEC User-Agent header.

```bash
git clone https://github.com/NilaySajal/agentic-financial-research-assistant.git
cd agentic-financial-research-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # set ANTHROPIC_API_KEY and SEC_USER_AGENT
```

Run it three ways:

```bash
# 1. CLI
finresearch research AAPL "What are the main risks to Apple's gross margin?"

# 2. API + UI
make api                    # http://localhost:8000/docs
make ui                     # http://localhost:8501

# 3. Docker
docker compose up --build   # API on :8000, UI on :8501
```

The first run downloads two models (MiniLM embeddings, about 90 MB; the DeBERTa NLI model, under 1 GB)
and caches filings under `data/`. Later runs on the same company reuse the index.

## The MCP servers

Both servers use the official MCP Python SDK (v2, `MCPServer`) over stdio and return JSON.

| Server | Tool | Purpose |
| --- | --- | --- |
| `sec-edgar` | `resolve_company(ticker)` | Ticker to legal name and CIK |
| | `list_filings(ticker, form_type, limit)` | Latest 10-K or 10-Q filings with accession numbers and URLs |
| | `get_filing_section(ticker, accession, section, max_chars)` | Plain text of `business`, `risk_factors` or `mdna` |
| `market-news` | `get_company_news(ticker, company_name, days, limit)` | Recent, de-duplicated headlines and summaries |

List them with `finresearch tools`, inspect them with the MCP Inspector
(`npx @modelcontextprotocol/inspector python -m finresearch.mcp_servers.sec_edgar_server`), or add
them to Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "sec-edgar": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "finresearch.mcp_servers.sec_edgar_server"],
      "env": { "SEC_USER_AGENT": "Your Name your.email@example.com", "DATA_DIR": "/absolute/path/to/data" }
    },
    "market-news": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "finresearch.mcp_servers.market_news_server"]
    }
  }
}
```

The SEC server respects EDGAR's fair-access rules: a descriptive User-Agent, at most about 7 requests
per second, and an on-disk cache (filing documents never expire; indexes refresh daily).

## API

`POST /research`

```json
{ "ticker": "MSFT", "question": "How fast is Intelligent Cloud growing?", "include_news": true, "forms": ["10-K", "10-Q"] }
```

Returns the Markdown report, the plan, every source (with a `cited` flag and relevance score), the
claim-by-claim verification, coverage gaps, warnings, and a per-agent timing trace. Unknown tickers
return 404; data-source failures return 502. `GET /health` reports the model, verifier, index size
and the MCP tools that are connected.

## Evaluation

`eval/questions.jsonl` holds 15 questions across tech, banks, pharma, energy and consumer companies.

```bash
finresearch eval              # writes eval/results/latest.md and a JSON file per run
```

Reported metrics: share of claims confirmed by the NLI verifier, citation coverage, share of
questions that needed a revision, coverage gaps, and mean / p95 latency. Run it after any prompt or
retrieval change and commit `latest.md` so results are comparable over time.

## Configuration

All settings are environment variables (see `.env.example`).

| Variable | Default | Notes |
| --- | --- | --- |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Any Claude model with tool use |
| `SEC_USER_AGENT` | (required) | `"Your Name your.email@example.com"` |
| `VECTOR_BACKEND` | `chroma` | `memory` for a throwaway in-process index |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Any sentence-transformers model |
| `VERIFIER` | `nli` | `lexical` is a fast heuristic for offline demos |
| `ENTAILMENT_THRESHOLD` | `0.5` | Minimum entailment probability for a supported claim |
| `MIN_SUPPORT_RATE` | `0.8` | Below this, the analyst revises |
| `MAX_REVISIONS` | `1` | Revision loop limit |
| `TOP_K` / `MAX_EVIDENCE` | `4` / `12` | Chunks per sub-question / total evidence passed to the analyst |
| `OFFLINE` | `false` | Serve only cached HTTP responses (demos without network) |

## Testing

```bash
make test
```

The suite runs fully offline: synthetic EDGAR and RSS fixtures for a fictional company are loaded
into the HTTP cache, the real MCP servers run in-process behind a real MCP client session, and a
scripted LLM stands in for Claude. It covers section extraction (including skipping the table of
contents), chunking, the MCP tools and their error handling, retrieval scoping, the revision loop,
claim splitting and verification, the compiled LangGraph graph, and the FastAPI endpoints.

## Project layout

```
src/finresearch/
  mcp_servers/        sec_edgar_server.py, market_news_server.py
  agents/             schemas, prompts, state, nodes (the agents), graph (LangGraph wiring)
  edgar.py news.py    data clients used by the MCP servers
  sections.py         10-K / 10-Q HTML to text and section extraction
  fetch.py            rate-limited HTTP with disk cache and offline mode
  chunking.py         paragraph-aware chunking with overlap
  vectorstore.py      ChromaDB and in-memory stores
  verification.py     claim splitting, NLI and lexical scorers
  mcp_client.py       MCP client sessions used by the retrieval agent
  service.py          one entry point for API, CLI and evaluation
  api/ ui/ cli.py evaluation.py
tests/                offline test suite and fixtures
eval/                 evaluation questions and results
docs/design.md        design decisions and trade-offs
```

## Limitations

- US companies that file 10-K / 10-Q only (no 20-F or 40-F foreign filers yet).
- Section extraction relies on standard "Item" headings; unusual filings may miss a section, which is
  reported as a warning.
- NLI verification checks that a cited passage entails a sentence. It does not check arithmetic the
  analyst performs across sources, so the prompt forbids derived figures.
- News comes from RSS headlines and summaries, not full articles.
- Not investment advice.

## License

MIT
