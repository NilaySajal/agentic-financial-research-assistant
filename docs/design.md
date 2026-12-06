# Design notes

Decisions, the alternatives considered, and what would change at larger scale.

## 1. Why MCP servers instead of plain Python functions

The retrieval agent could call `EdgarClient` directly. Wrapping the data sources as MCP servers costs
one subprocess per server and buys three things:

- **Reuse.** The same servers work in Claude Desktop, MCP Inspector or another team's agent, with no
  code from this repo.
- **Isolation.** Network access, rate limiting and caching live behind a narrow, typed tool interface.
  The agent sees `get_filing_section(ticker, accession, section)`, not HTTP.
- **Failure contracts.** Expected failures (unknown ticker, missing section, feed down) are raised as
  MCP `ToolError`s, so the message reaches the client. Unexpected crashes are reported generically and
  logged on the server. The retrieval agent turns tool errors into warnings and keeps going; only an
  unknown ticker stops the run (HTTP 404).

Tools return JSON strings so every client parses them the same way, regardless of whether it reads
structured content.

## 2. Workflow shape: fixed graph with one loop

The graph is `planner -> retrieval -> analyst -> verifier -> (analyst | finalize)`.

A free-form ReAct agent that chooses tools turn by turn was the alternative. For this task the steps
are known in advance, so a fixed graph is cheaper (one planning call instead of many tool-selection
calls), easier to test node by node, and predictable in latency. The "agentic" decisions are where
they add value: the planner decides what to read, retrieval decides what is relevant and flags gaps,
and the verifier decides whether the draft goes back for revision.

Each node is a plain async function `(state, deps) -> update`. LangGraph only wires them, so unit
tests drive the nodes without LangGraph, and `build_graph(deps)` binds dependencies through closures
rather than globals.

## 3. Retrieval

- **Fetch only what the plan needs.** Sections are pulled per (form, section) pair the planner
  requested. A 10-K can run to hundreds of pages; the sections a question needs are a fraction of it.
- **Idempotent indexing.** Chunk ids are `ticker:accession:section:n`, and a document is skipped if any
  chunk with its `doc_id` exists. The second question about the same company indexes nothing new.
- **Scoped search.** Each sub-question searches only the documents fetched for this request
  (`doc_id $in [...]`), so an older 10-K left in the index from a previous run cannot leak in.
- **Round-robin evidence selection.** Taking the global top-12 chunks lets one sub-question crowd out
  the others. Selecting rank 1 of every sub-question, then rank 2, and so on keeps coverage balanced.
- **Chunking.** 1,200 characters with 200 overlap on paragraph and sentence boundaries: small enough
  for the NLI model's 512-token window, large enough to keep a figure with its context.

## 4. Verification

The analyst must cite each factual sentence. The verifier:

1. Splits the draft into sentences, attaching citations even when the model places them after the
   full stop.
2. Skips headings and the "Coverage gaps" section (statements about missing evidence are not claims).
3. Scores each (cited passage, sentence) pair with `cross-encoder/nli-deberta-v3-base` and keeps the
   best-scoring cited source. Long passages are scored in overlapping windows.
4. Labels each claim: supported (entailment >= threshold), unsupported, uncited, or invalid citation.

If the support rate is below `MIN_SUPPORT_RATE`, the analyst gets the failed claims and rewrites once.
The final note always reports what was not confirmed instead of hiding it.

This mirrors a production pattern: entailment-based evaluation of chatbot answers against knowledge
base articles, used there to classify answers as correct, incorrect or graceful declines.

Known gaps: NLI does not check arithmetic across sources, and it can be fooled by a claim that is
entailed by the passage but misleading in context. The lexical scorer exists only for offline tests.

## 5. Cost and latency

Per question: one planner call, one analyst call (two with a revision), one NLI pair per cited source
per claim (CPU is fine at this volume), and network time for the first fetch of a filing. The analyst
call should dominate latency once a company is cached; measure it with `finresearch eval`, which
reports mean and p95 latency. A semaphore limits concurrent runs per API process.

## 6. What I would add next

- LangSmith or Langfuse tracing, and a Ragas faithfulness score next to the NLI score.
- XBRL financial data (`companyfacts` API) as a third MCP tool, so figures come from structured data.
- Streaming node-by-node progress to the UI (LangGraph `astream`).
- Hybrid retrieval (BM25 + embeddings) for exact figures and line-item names.
- A Postgres-backed LangGraph checkpointer so long runs can resume.
