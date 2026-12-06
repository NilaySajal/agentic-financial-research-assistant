"""Turn SEC filing HTML into plain text and cut out named sections.

10-K and 10-Q documents list every Item twice: once in the table of contents and
once as the real heading. We match headings only at the start of a line and keep
the *longest* span between a start heading and the next end heading, which skips
the short table-of-contents entries.
"""

from __future__ import annotations

import bisect
import re

from bs4 import BeautifulSoup

SECTION_LABELS = {
    "business": "Business",
    "risk_factors": "Risk Factors",
    "mdna": "Management's Discussion and Analysis",
}

_SEP = r"\s*[.:\-–—]?\s*"
_MDNA = r"management\W{0,2}s?\s+discussion"

# form -> section -> (start pattern, [end patterns]); each pattern follows "Item"
SECTION_PATTERNS: dict[str, dict[str, tuple[str, list[str]]]] = {
    "10-K": {
        "business": (rf"1{_SEP}business\b", [rf"1a{_SEP}risk\s+factors", rf"2{_SEP}properties"]),
        "risk_factors": (
            rf"1a{_SEP}risk\s+factors",
            [rf"1b{_SEP}unresolved", rf"1c{_SEP}cybersecurity", rf"2{_SEP}properties"],
        ),
        "mdna": (rf"7{_SEP}{_MDNA}", [rf"7a{_SEP}quantitative", rf"8{_SEP}financial\s+statements"]),
    },
    "10-Q": {
        "mdna": (rf"2{_SEP}{_MDNA}", [rf"3{_SEP}quantitative", rf"4{_SEP}controls"]),
        "risk_factors": (
            rf"1a{_SEP}risk\s+factors",
            [rf"2{_SEP}unregistered", rf"3{_SEP}defaults", rf"5{_SEP}other\s+information", rf"6{_SEP}exhibits"],
        ),
    },
}

_BLOCK_TAGS = [
    "p", "div", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote",
]
_MIN_SECTION_CHARS = 300


class SectionNotFound(LookupError):
    """The requested section could not be located in the filing."""


def supported_sections(form: str) -> list[str]:
    return list(SECTION_PATTERNS.get(normalize_form(form), {}))


def normalize_form(form: str) -> str:
    return form.strip().upper().removesuffix("/A")


def html_to_text(html: str | bytes) -> str:
    """Convert filing HTML (including inline XBRL) to readable plain text."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # pragma: no cover - lxml missing
        soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "head", "title", "noscript"]):
        tag.decompose()
    # Inline XBRL hides machine-readable facts in <ix:header> / display:none blocks.
    for tag in soup.find_all(re.compile(r"^ix:header$", re.I)):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(["td", "th"]):
        tag.insert_after(" ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_after("\n")

    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("​", "")
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.split("\n")]

    out: list[str] = []
    for line in lines:
        if line:
            out.append(line)
        elif out and out[-1] != "":
            out.append("")
    return "\n".join(out).strip()


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"^[ \t]*item\s*{pattern}", re.IGNORECASE | re.MULTILINE)


def extract_section(text: str, form: str, section: str) -> str:
    """Return the body text of ``section`` (e.g. ``"risk_factors"``) from a filing's text."""
    form_key = normalize_form(form)
    patterns = SECTION_PATTERNS.get(form_key)
    if not patterns or section not in patterns:
        raise SectionNotFound(f"Section '{section}' is not supported for form {form}")

    start_pattern, end_patterns = patterns[section]
    starts = list(_compile(start_pattern).finditer(text))
    if not starts:
        raise SectionNotFound(f"No '{SECTION_LABELS[section]}' heading found in {form}")

    end_positions = sorted({m.start() for p in end_patterns for m in _compile(p).finditer(text)})

    best = ""
    for match in starts:
        i = bisect.bisect_right(end_positions, match.end())
        end = end_positions[i] if i < len(end_positions) else len(text)
        body = text[match.end() : end].strip()
        if len(body) > len(best):
            best = body

    if len(best) < _MIN_SECTION_CHARS:
        raise SectionNotFound(f"'{SECTION_LABELS[section]}' in {form} is empty or only a table-of-contents entry")
    return best
