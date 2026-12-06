"""Streamlit front end. Talks to the FastAPI service.

Run:  streamlit run src/finresearch/ui/streamlit_app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
STATUS_ICON = {"supported": "✅", "unsupported": "❌", "uncited": "⚠️", "invalid_citation": "⚠️"}
EXAMPLES = [
    ("AAPL", "What are the main risks to Apple's gross margin, and how did margins change in the latest year?"),
    ("NVDA", "How dependent is NVIDIA on data center revenue, and what supply constraints does it disclose?"),
    ("JPM", "How did net interest income change, and what credit risks does JPMorgan highlight?"),
]

st.set_page_config(page_title="Agentic Financial Research Assistant", page_icon="📈", layout="wide")
st.title("Agentic Financial Research Assistant")
st.caption("Planner, retrieval, analyst and verifier agents over SEC filings and news, with every claim checked against its source.")

with st.sidebar:
    st.subheader("Request")
    example = st.selectbox("Example", ["(custom)"] + [f"{t}: {q[:50]}..." for t, q in EXAMPLES])
    default_ticker, default_question = ("", "")
    if example != "(custom)":
        default_ticker, default_question = EXAMPLES[[f"{t}: {q[:50]}..." for t, q in EXAMPLES].index(example)]
    ticker = st.text_input("Ticker", value=default_ticker or "AAPL", max_chars=10)
    question = st.text_area("Question", value=default_question or EXAMPLES[0][1], height=120)
    forms = st.multiselect("Filings", ["10-K", "10-Q"], default=["10-K", "10-Q"])
    include_news = st.toggle("Include recent news", value=True)
    run = st.button("Run research", type="primary", width="stretch")
    st.divider()
    st.caption(f"API: {API_URL}")

if run:
    if not forms:
        st.error("Choose at least one filing type.")
        st.stop()
    with st.status("Planning, retrieving filings over MCP, drafting and verifying...", expanded=False):
        try:
            response = requests.post(
                f"{API_URL}/research",
                json={"ticker": ticker, "question": question, "include_news": include_news, "forms": forms},
                timeout=600,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
            st.stop()
    if response.status_code != 200:
        detail = response.json().get("detail") if response.headers.get("content-type", "").startswith("application/json") else response.text
        st.error(f"Request failed ({response.status_code}): {detail}")
        st.stop()
    st.session_state["result"] = response.json()

result = st.session_state.get("result")
if result:
    v = result["verification"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Claims confirmed", f"{v['support_rate']:.0%}", f"{v['supported']} of {v['total_claims']}", delta_color="off")
    c2.metric("Citation coverage", f"{v['citation_coverage']:.0%}")
    c3.metric("Sources used", sum(s["cited"] for s in result["sources"]))
    c4.metric("Time", f"{result['elapsed_s']:.0f} s", f"{result['revisions']} revision(s)", delta_color="off")

    for warning in result["warnings"]:
        st.warning(warning)

    report_tab, verify_tab, sources_tab, plan_tab = st.tabs(["Report", "Verification", "Sources", "Plan & trace"])
    with report_tab:
        st.markdown(result["report_markdown"])
        st.download_button(
            "Download Markdown", result["report_markdown"], file_name=f"{result['ticker']}_research.md", mime="text/markdown"
        )
    with verify_tab:
        st.caption(f"Verifier: {v['verifier']} (entailment threshold {v['threshold']})")
        st.dataframe(
            [
                {
                    "": STATUS_ICON.get(c["status"], ""),
                    "Claim": c["text"],
                    "Cites": ", ".join(c["citations"]),
                    "Status": c["status"],
                    "Entailment": c["score"],
                    "Best source": c["best_source"],
                }
                for c in v["claims"]
            ],
            width="stretch",
            hide_index=True,
        )
    with sources_tab:
        for s in result["sources"]:
            label = f"[{s['id']}] {s['title']}" + ("" if s["cited"] else " (retrieved, not cited)")
            with st.expander(label):
                st.caption(f"{s['source_type']} · {s['date']} · relevance {s['score']:.2f}")
                st.write(s["excerpt"] + "...")
                if s["url"]:
                    st.link_button("Open source", s["url"])
    with plan_tab:
        st.write(result["plan"]["rationale"])
        for sq in result["plan"]["sub_questions"]:
            st.markdown(f"- **{sq['question']}** (sources: {', '.join(sq['sources'])}; sections: {', '.join(sq['sections']) or 'n/a'})")
        if result["coverage_gaps"]:
            st.info("No evidence found for: " + "; ".join(result["coverage_gaps"]))
        st.dataframe(
            [{"Agent": t["node"], "ms": t["ms"], "Detail": str(t["detail"])} for t in result["trace"]],
            width="stretch",
            hide_index=True,
        )
else:
    st.info("Pick a ticker and a question in the sidebar, then run the research.")
