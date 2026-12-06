"""Synthetic SEC and RSS fixtures for a fictional company, "Acme Robotics Inc." (ACME).

All figures here are invented for tests. They mimic the structure of real EDGAR
responses (ticker map, submissions index, inline-XBRL 10-K/10-Q HTML, RSS feeds).
"""

import json

CIK = 1234567
TICKER = "ACME"
NAME = "Acme Robotics Inc."
K_ACCESSION = "0001234567-26-000010"
Q_ACCESSION = "0001234567-26-000042"
K_DOC = "acme-20260131.htm"
Q_DOC = "acme-20260430.htm"

TICKERS_JSON = json.dumps(
    {
        "0": {"cik_str": CIK, "ticker": TICKER, "title": NAME},
        "1": {"cik_str": 7654321, "ticker": "BRK-B", "title": "Example Holdings"},
    }
).encode()

SUBMISSIONS_JSON = json.dumps(
    {
        "cik": str(CIK),
        "name": NAME,
        "filings": {
            "recent": {
                "accessionNumber": [Q_ACCESSION, "0001234567-26-000011", K_ACCESSION, "0001234567-25-000040"],
                "form": ["10-Q", "10-K/A", "10-K", "10-Q"],
                "filingDate": ["2026-06-05", "2026-03-20", "2026-03-15", "2025-12-05"],
                "reportDate": ["2026-04-30", "2026-01-31", "2026-01-31", "2025-10-31"],
                "primaryDocument": [Q_DOC, "acme-10ka.htm", K_DOC, "acme-20251031.htm"],
            }
        },
    }
).encode()

_RISK = (
    "Our business depends on a small number of contract manufacturers in Taiwan. "
    "A disruption at these suppliers could delay shipments of our warehouse robots and reduce revenue. "
    "Rising interest rates may cause customers to delay automation projects. "
    "We face intense competition from larger industrial automation companies with greater resources. "
)
_MDNA = (
    "Total revenue for fiscal 2026 was $812 million, an increase of 18% compared with fiscal 2025. "
    "Recurring software subscription revenue grew 41% to $205 million. "
    "Gross margin declined to 38.5% from 40.2% because of higher component costs. "
    "Operating cash flow was $96 million and we ended the year with $420 million in cash. "
)
_BUSINESS = (
    "Acme Robotics designs autonomous mobile robots and fleet software for warehouses and factories. "
    "We sell to logistics, retail and automotive customers in North America and Europe. "
)


def ten_k_html() -> bytes:
    filler = "<p>" + ("Additional discussion of operating matters. " * 12) + "</p>"
    return f"""<html><head><title>10-K</title></head><body>
<div style="display:none"><ix:header>Hidden XBRL facts Item 1A. Risk Factors hidden</ix:header></div>
<p>TABLE OF CONTENTS</p>
<table>
<tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
<tr><td>Item 1A.</td><td>Risk Factors</td><td>9</td></tr>
<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>20</td></tr>
<tr><td>Item 2.</td><td>Properties</td><td>21</td></tr>
<tr><td>Item 7.</td><td>Management&#8217;s Discussion and Analysis</td><td>30</td></tr>
<tr><td>Item 7A.</td><td>Quantitative and Qualitative Disclosures</td><td>45</td></tr>
<tr><td>Item 8.</td><td>Financial Statements</td><td>47</td></tr>
</table>
<div><span style="font-weight:bold">Item 1.</span> <span>Business</span></div>
<p>{_BUSINESS}</p>{filler}
<div><b>Item 1A. Risk Factors</b></div>
<p>{_RISK}</p>{filler}
<div><b>Item 1B. Unresolved Staff Comments</b></div><p>None.</p>
<div><b>Item 1C. Cybersecurity</b></div><p>We maintain a security program.</p>
<div><b>Item 2. Properties</b></div><p>We lease our headquarters in Austin, Texas.</p>
<div><b>ITEM 7. MANAGEMENT&#8217;S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION</b></div>
<p>{_MDNA}</p>{filler}
<div><b>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</b></div><p>Not material.</p>
<div><b>Item 8. Financial Statements</b></div><p>See below.</p>
</body></html>""".encode()


def ten_q_html() -> bytes:
    filler = "<p>" + ("Further detail on the quarter. " * 15) + "</p>"
    return f"""<html><body>
<p>PART I. FINANCIAL INFORMATION</p>
<div><b>Item 2. Management's Discussion and Analysis of Financial Condition and Results of Operations</b></div>
<p>Revenue for the first quarter of fiscal 2027 was $221 million, up 22% year over year.
Backlog reached $640 million at April 30, 2026.</p>{filler}
<div><b>Item 3. Quantitative and Qualitative Disclosures About Market Risk</b></div><p>No changes.</p>
<div><b>Item 4. Controls and Procedures</b></div><p>Effective.</p>
<p>PART II. OTHER INFORMATION</p>
<div><b>Item 1A. Risk Factors</b></div><p>There have been no material changes.</p>
<div><b>Item 6. Exhibits</b></div>
</body></html>""".encode()


YAHOO_RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>ACME</title>
<item><title>Acme Robotics wins $150 million contract with national grocery chain</title>
<link>https://news.example.com/acme-grocery</link><pubDate>Mon, 01 Jun 2026 14:00:00 +0000</pubDate>
<description>Acme Robotics will deploy 2,000 robots across 40 distribution centers.</description></item>
<item><title>Old story about Acme</title><link>https://news.example.com/old</link>
<pubDate>Mon, 01 Jan 2024 10:00:00 +0000</pubDate><description>Old.</description></item>
</channel></rss>"""

GOOGLE_RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Google News</title>
<item><title>Acme Robotics wins $150 million contract with national grocery chain - Reuters</title>
<link>https://news.google.com/articles/dup</link><pubDate>Mon, 01 Jun 2026 15:00:00 +0000</pubDate>
<source url="https://www.reuters.com">Reuters</source><description>&lt;a href="x"&gt;Duplicate&lt;/a&gt;</description></item>
<item><title>Acme Robotics faces supplier delays in Taiwan - Bloomberg</title>
<link>https://news.google.com/articles/delays</link><pubDate>Tue, 02 Jun 2026 09:30:00 +0000</pubDate>
<source url="https://www.bloomberg.com">Bloomberg</source>
<description>Shipments of the Acme AMR-7 robot slipped by several weeks after a supplier shortage.</description></item>
</channel></rss>"""
