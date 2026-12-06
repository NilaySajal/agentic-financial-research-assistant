"""Typed contracts shared by the agents, the service and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SourceKind = Literal["10-K", "10-Q", "news"]
SectionName = Literal["business", "risk_factors", "mdna"]


class SubQuestion(BaseModel):
    question: str = Field(min_length=5, description="A focused question the evidence must answer.")
    sources: list[SourceKind] = Field(
        min_length=1, description="Where to look: '10-K' (annual), '10-Q' (quarterly) and/or 'news'."
    )
    sections: list[SectionName] = Field(
        default_factory=list,
        description="Filing sections to read: 'business', 'risk_factors', 'mdna'. Empty for news-only questions.",
    )


class ResearchPlan(BaseModel):
    """The planner agent's output."""

    rationale: str = Field(default="", description="One or two sentences on how the plan answers the question.")
    sub_questions: list[SubQuestion] = Field(min_length=1, max_length=5)


class ResearchRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, examples=["AAPL"])
    question: str = Field(min_length=5, max_length=500, examples=["What are the main risks to Apple's margins?"])
    include_news: bool = True
    forms: list[Literal["10-K", "10-Q"]] = Field(default_factory=lambda: ["10-K", "10-Q"], min_length=1)

    @field_validator("ticker")
    @classmethod
    def _ticker(cls, value: str) -> str:
        value = value.strip().upper()
        if not all(ch.isalnum() or ch in ".-" for ch in value):
            raise ValueError("ticker may contain only letters, digits, '.' and '-'")
        return value


class SourceOut(BaseModel):
    id: str
    title: str
    url: str
    source_type: str
    form: str = ""
    section: str = ""
    date: str = ""
    score: float = 0.0
    cited: bool = False
    excerpt: str = ""


class ClaimOut(BaseModel):
    text: str
    citations: list[str]
    section: str
    status: str
    score: float
    best_source: str


class VerificationOut(BaseModel):
    verifier: str
    threshold: float
    total_claims: int
    supported: int
    unsupported: int
    uncited: int
    invalid_citation: int
    support_rate: float
    citation_coverage: float
    claims: list[ClaimOut]


class TraceStep(BaseModel):
    node: str
    ms: int
    detail: dict = Field(default_factory=dict)


class ResearchResult(BaseModel):
    ticker: str
    company: str
    question: str
    plan: ResearchPlan
    report_markdown: str
    sources: list[SourceOut]
    verification: VerificationOut
    revisions: int
    coverage_gaps: list[str]
    warnings: list[str]
    trace: list[TraceStep]
    elapsed_s: float
    model: str
