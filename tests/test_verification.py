import pytest

from finresearch.verification import LexicalScorer, premise_windows, split_claims, verify_claims

NOTE = """# Acme (ACME): results

## Summary
Revenue grew 18% to $812 million in fiscal 2026 [S1]. Gross margin fell to 38.5% [S1, S2].
Management expects strong demand. [S2]

## Key findings
- **Software** revenue grew 41% to $205 million [S3].
- Acme is the market leader in every region.
- Backlog reached $640 million [S9].

## Coverage gaps
- The filings do not discuss pricing strategy in detail.
"""

EVIDENCE = {
    "S1": "Total revenue for fiscal 2026 was $812 million, an increase of 18%. Gross margin declined to 38.5%.",
    "S2": "Management expects strong demand for warehouse automation.",
    "S3": "Recurring software subscription revenue grew 41% to $205 million.",
}


def test_split_claims_extracts_sentences_and_citations():
    claims = split_claims(NOTE)
    texts = [c.text for c in claims]
    assert texts[0] == "Revenue grew 18% to $812 million in fiscal 2026."
    assert claims[1].citations == ("S1", "S2")
    assert claims[2].citations == ("S2",)  # citation placed after the full stop still attaches
    assert texts[3] == "Software revenue grew 41% to $205 million."
    assert all("pricing strategy" not in t for t in texts)  # coverage gaps are not claims


def test_verify_statuses():
    report = verify_claims(split_claims(NOTE), EVIDENCE, LexicalScorer(), threshold=0.6)
    status = {c.text: c.status for c in report.claims}
    assert status["Revenue grew 18% to $812 million in fiscal 2026."] == "supported"
    assert status["Software revenue grew 41% to $205 million."] == "supported"
    assert status["Acme is the market leader in every region."] == "uncited"
    assert status["Backlog reached $640 million."] == "invalid_citation"
    assert report.total == 6
    assert report.citation_coverage == pytest.approx(5 / 6)


def test_wrong_number_is_unsupported():
    claims = split_claims("Revenue grew 25% to $812 million [S1].")
    report = verify_claims(claims, EVIDENCE, LexicalScorer(), threshold=0.5)
    assert report.claims[0].status == "unsupported"


def test_best_source_wins():
    claims = split_claims("Software subscription revenue grew 41% [S2, S3].")
    result = verify_claims(claims, EVIDENCE, LexicalScorer()).claims[0]
    assert result.best_source == "S3" and result.status == "supported"


def test_premise_windows():
    assert premise_windows("short") == ["short"]
    windows = premise_windows("x" * 4000, size=1500, overlap=300)
    assert len(windows) == 4 and all(len(w) <= 1500 for w in windows)


def test_nli_scorer_if_available():
    pytest.importorskip("sentence_transformers")
    from finresearch.verification import NLIScorer

    scorer = NLIScorer("cross-encoder/nli-deberta-v3-xsmall")
    entailed, contradicted = scorer.entailment_scores(
        [
            ("Revenue was $812 million, up 18%.", "Revenue increased 18%."),
            ("Revenue was $812 million, up 18%.", "Revenue fell sharply."),
        ]
    )
    assert entailed > 0.5 > contradicted
