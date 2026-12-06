from finresearch.evaluation import load_questions, summarize, to_markdown


def test_question_set_is_valid():
    questions = load_questions("eval/questions.jsonl")
    assert len(questions) == 15
    assert all(q.ticker.isupper() for q in questions)


def test_summary_and_markdown():
    rows = [
        {"ticker": "A", "question": "q1", "claims": 10, "supported": 9, "support_rate": 0.9, "citation_coverage": 1.0, "revisions": 0, "gaps": 0, "latency_s": 20.0},
        {"ticker": "B", "question": "q2", "claims": 10, "supported": 7, "support_rate": 0.7, "citation_coverage": 0.9, "revisions": 1, "gaps": 1, "latency_s": 40.0},
        {"ticker": "C", "question": "q3", "error": "Unknown ticker"},
    ]
    summary = summarize(rows)
    assert summary["completed"] == 2
    assert summary["claim_support_rate"] == 0.8
    assert summary["revision_rate"] == 0.5
    markdown = to_markdown(summary, rows, "test-model")
    assert "| Claims confirmed by NLI (all claims) | 80.0% |" in markdown
    assert "error: Unknown ticker" in markdown
