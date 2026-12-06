"""Claim-level citation checking.

The analyst must cite every factual sentence as [S1], [S2]... This module splits a
draft into claims, pairs each claim with the evidence it cites, and asks a scorer
how strongly the evidence entails the claim. The default scorer is an NLI
cross-encoder; a lexical scorer exists for tests and offline runs.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

CITATION_GROUP = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_CITES_AFTER_PUNCT = re.compile(r"([.!?])\s*((?:\[S\d+(?:\s*,\s*S\d+)*\]\s*)+)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_LIST_MARKER = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
SKIP_SECTIONS = {"coverage gaps", "sources", "verification", "disclaimer"}
MIN_CLAIM_WORDS = 4

Status = Literal["supported", "unsupported", "uncited", "invalid_citation"]


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[str, ...]
    section: str


@dataclass
class ClaimResult:
    text: str
    citations: list[str]
    section: str
    status: Status
    score: float = 0.0
    best_source: str = ""


@dataclass
class VerificationReport:
    claims: list[ClaimResult] = field(default_factory=list)
    verifier: str = ""
    threshold: float = 0.5

    @property
    def total(self) -> int:
        return len(self.claims)

    def count(self, status: Status) -> int:
        return sum(1 for c in self.claims if c.status == status)

    @property
    def support_rate(self) -> float:
        return self.count("supported") / self.total if self.total else 0.0

    @property
    def citation_coverage(self) -> float:
        return (self.total - self.count("uncited")) / self.total if self.total else 0.0

    @property
    def flagged(self) -> list[ClaimResult]:
        return [c for c in self.claims if c.status != "supported"]

    def to_dict(self) -> dict:
        return {
            "verifier": self.verifier,
            "threshold": self.threshold,
            "total_claims": self.total,
            "supported": self.count("supported"),
            "unsupported": self.count("unsupported"),
            "uncited": self.count("uncited"),
            "invalid_citation": self.count("invalid_citation"),
            "support_rate": round(self.support_rate, 4),
            "citation_coverage": round(self.citation_coverage, 4),
            "claims": [asdict(c) for c in self.claims],
        }


# --------------------------------------------------------------------------- claims
def _normalise_line(line: str) -> str:
    line = _LIST_MARKER.sub("", line)
    line = line.replace("**", "").replace("__", "")
    # "grew 5%. [S1]" -> "grew 5% [S1]."  so the citation stays with its sentence
    return _CITES_AFTER_PUNCT.sub(lambda m: f" {m.group(2).strip()}{m.group(1)}", line)


def split_claims(markdown: str) -> list[Claim]:
    """Split a markdown note into citable claims (sentences), skipping headings and meta sections."""
    claims: list[Claim] = []
    section = ""
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(">") or set(line) <= {"-", "*", "_"}:
            continue
        if line.startswith("#"):
            section = line.lstrip("#").strip().lower()
            continue
        if section in SKIP_SECTIONS or section.startswith("disclaimer"):
            continue
        for sentence in _SENTENCE_SPLIT.split(_normalise_line(line)):
            cites: list[str] = []
            for group in CITATION_GROUP.findall(sentence):
                for cite in group.split(","):
                    cite = cite.strip()
                    if cite not in cites:
                        cites.append(cite)
            text = CITATION_GROUP.sub("", sentence)
            text = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(text.split())).strip()
            if len(re.findall(r"[A-Za-z0-9$%]+", text)) < MIN_CLAIM_WORDS:
                continue
            claims.append(Claim(text=text, citations=tuple(cites), section=section))
    return claims


# --------------------------------------------------------------------------- scorers
class EntailmentScorer(Protocol):
    name: str

    def entailment_scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return P(premise entails hypothesis) for each (premise, hypothesis) pair."""
        ...


_STOPWORDS = set(
    "the a an and or of to in on for with by as at from that this these those is are was were be been being "
    "it its their our we they which who whom has have had will would could should may might can also than "
    "such into over under about more most other its company company's".split()
)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if w not in _STOPWORDS}


class LexicalScorer:
    """Heuristic stand-in for NLI: every number must appear in the premise, and the
    score is the share of the claim's content words found there. Fast, no model, but
    blind to paraphrase and negation; use only for tests and offline demos."""

    name = "lexical"

    def entailment_scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores = []
        for premise, hypothesis in pairs:
            if not _numbers(hypothesis) <= _numbers(premise):
                scores.append(0.0)
                continue
            words = _content_words(hypothesis)
            if not words:
                scores.append(0.0)
                continue
            premise_words = _content_words(premise)
            scores.append(len(words & premise_words) / len(words))
        return scores


class NLIScorer:
    """Cross-encoder NLI model (default: cross-encoder/nli-deberta-v3-base)."""

    name = "nli"

    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._entail_idx = 1

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            config = getattr(self._model, "config", None) or getattr(getattr(self._model, "model", None), "config", None)
            id2label = getattr(config, "id2label", None) or {}
            for idx, label in id2label.items():
                if str(label).lower().startswith("entail"):
                    self._entail_idx = int(idx)
        return self._model

    def entailment_scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        model = self._load()
        probs = model.predict(list(pairs), apply_softmax=True, batch_size=self.batch_size, show_progress_bar=False)
        return [float(row[self._entail_idx]) for row in probs]


def build_scorer(settings) -> EntailmentScorer:
    return LexicalScorer() if settings.verifier == "lexical" else NLIScorer(settings.nli_model)


# --------------------------------------------------------------------------- verify
def premise_windows(text: str, size: int = 1500, overlap: int = 300) -> list[str]:
    """NLI models read ~512 tokens; long evidence is scored window by window (best window wins)."""
    if len(text) <= size:
        return [text]
    windows, start = [], 0
    while start < len(text):
        windows.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return windows


def verify_claims(
    claims: Sequence[Claim],
    evidence: dict[str, str],
    scorer: EntailmentScorer,
    threshold: float = 0.5,
) -> VerificationReport:
    """Score every cited claim against the evidence it cites (its best-scoring source decides)."""
    results: list[ClaimResult] = []
    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, str]] = []
    for i, claim in enumerate(claims):
        valid = [c for c in claim.citations if c in evidence]
        if not claim.citations:
            status: Status = "uncited"
        elif not valid:
            status = "invalid_citation"
        else:
            status = "unsupported"  # upgraded below if any cited source entails it
            for source_id in valid:
                for window in premise_windows(evidence[source_id]):
                    pairs.append((window, claim.text))
                    owners.append((i, source_id))
        results.append(ClaimResult(claim.text, list(claim.citations), claim.section, status))

    for (i, source_id), score in zip(owners, scorer.entailment_scores(pairs), strict=True):
        if score > results[i].score:
            results[i].score = round(score, 4)
            results[i].best_source = source_id
    for result in results:
        if result.status == "unsupported" and result.score >= threshold:
            result.status = "supported"
    return VerificationReport(claims=results, verifier=scorer.name, threshold=threshold)
