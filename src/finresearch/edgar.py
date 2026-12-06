"""Client for SEC EDGAR's free public APIs (no API key, but a User-Agent is required)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .fetch import HttpFetcher
from .sections import SECTION_LABELS, extract_section, html_to_text, normalize_form, supported_sections

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

INDEX_TTL = 24 * 3600  # ticker list and filing index change daily; documents never change
SUPPORTED_FORMS = ("10-K", "10-Q")


class EdgarError(LookupError):
    """A ticker, filing or section could not be found."""


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: int
    name: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Filing:
    accession: str
    form: str
    filed: str
    report_date: str
    primary_document: str
    url: str

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


class EdgarClient:
    def __init__(self, fetcher: HttpFetcher, *, require_user_agent: bool = True) -> None:
        if require_user_agent and not fetcher.offline and "@" not in fetcher.user_agent:
            raise EdgarError(
                "SEC EDGAR requires SEC_USER_AGENT in the form 'Your Name your.email@example.com'."
            )
        self.fetcher = fetcher
        self._tickers: dict[str, Company] | None = None

    # ------------------------------------------------------------ companies
    def _load_tickers(self) -> dict[str, Company]:
        if self._tickers is None:
            raw = json.loads(self.fetcher.get(TICKERS_URL, ttl=INDEX_TTL))
            self._tickers = {
                normalize_ticker(row["ticker"]): Company(normalize_ticker(row["ticker"]), int(row["cik_str"]), row["title"])
                for row in raw.values()
            }
        return self._tickers

    def resolve(self, ticker: str) -> Company:
        key = normalize_ticker(ticker)
        company = self._load_tickers().get(key)
        if company is None:
            raise EdgarError(f"Unknown ticker: {ticker}")
        return company

    # -------------------------------------------------------------- filings
    def _submissions(self, cik: int) -> dict:
        return json.loads(self.fetcher.get(SUBMISSIONS_URL.format(cik=cik), ttl=INDEX_TTL))

    def filings(self, ticker: str, form: str = "10-K", limit: int = 3) -> list[Filing]:
        form = normalize_form(form)
        if form not in SUPPORTED_FORMS:
            raise EdgarError(f"Unsupported form {form}; choose one of {', '.join(SUPPORTED_FORMS)}")
        company = self.resolve(ticker)
        recent = self._submissions(company.cik).get("filings", {}).get("recent", {})
        report_dates = recent.get("reportDate") or []
        results: list[Filing] = []
        for i, row_form in enumerate(recent.get("form", [])):
            if row_form != form:  # exact match skips amendments such as 10-K/A
                continue
            accession = recent["accessionNumber"][i]
            document = recent["primaryDocument"][i]
            results.append(
                Filing(
                    accession=accession,
                    form=row_form,
                    filed=recent["filingDate"][i],
                    report_date=(report_dates[i] if i < len(report_dates) else "") or "",
                    primary_document=document,
                    url=ARCHIVE_URL.format(cik=company.cik, accession=accession.replace("-", ""), document=document),
                )
            )
        results.sort(key=lambda f: f.filed, reverse=True)
        return results[: max(1, limit)]

    def filing(self, ticker: str, accession: str) -> Filing:
        for form in SUPPORTED_FORMS:
            for filing in self.filings(ticker, form, limit=1000):
                if filing.accession == accession:
                    return filing
        raise EdgarError(f"Filing {accession} not found among recent 10-K/10-Q filings for {ticker}")

    def section(self, ticker: str, accession: str, section: str, max_chars: int = 60_000) -> dict:
        filing = self.filing(ticker, accession)
        if section not in supported_sections(filing.form):
            raise EdgarError(
                f"Section '{section}' is not available for {filing.form}; "
                f"choose one of {', '.join(supported_sections(filing.form))}"
            )
        text = html_to_text(self.fetcher.get(filing.url))
        try:
            body = extract_section(text, filing.form, section)
        except LookupError as exc:
            raise EdgarError(str(exc)) from exc
        truncated = len(body) > max_chars
        return {
            "ticker": normalize_ticker(ticker),
            "accession": filing.accession,
            "form": filing.form,
            "filed": filing.filed,
            "section": section,
            "section_label": SECTION_LABELS[section],
            "url": filing.url,
            "chars": len(body),
            "truncated": truncated,
            "text": body[:max_chars],
        }
