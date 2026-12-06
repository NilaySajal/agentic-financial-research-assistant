import pytest

from finresearch.sections import SectionNotFound, extract_section, html_to_text
from tests.fixtures import data


def test_html_to_text_drops_hidden_xbrl_and_keeps_lines():
    text = html_to_text(data.ten_k_html())
    assert "Hidden XBRL facts" not in text
    assert "Item 1A. Risk Factors" in text
    assert "\n\n\n" not in text


def test_risk_factors_skips_table_of_contents():
    text = html_to_text(data.ten_k_html())
    body = extract_section(text, "10-K", "risk_factors")
    assert body.startswith("Our business depends on a small number of contract manufacturers")
    assert "Unresolved Staff Comments" not in body


def test_mdna_handles_curly_apostrophe_and_caps():
    text = html_to_text(data.ten_k_html())
    body = extract_section(text, "10-K", "mdna")
    assert "Total revenue for fiscal 2026 was $812 million" in body
    assert "Quantitative and Qualitative" not in body


def test_business_section():
    body = extract_section(html_to_text(data.ten_k_html()), "10-K", "business")
    assert body.startswith("Acme Robotics designs autonomous mobile robots")


def test_ten_q_mdna():
    body = extract_section(html_to_text(data.ten_q_html()), "10-Q", "mdna")
    assert "Revenue for the first quarter of fiscal 2027 was $221 million" in body


def test_short_section_is_reported_missing():
    with pytest.raises(SectionNotFound):
        extract_section(html_to_text(data.ten_q_html()), "10-Q", "risk_factors")


def test_unsupported_section():
    with pytest.raises(SectionNotFound):
        extract_section("Item 1. Business", "10-Q", "business")
