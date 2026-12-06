"""Runtime configuration, read from environment variables (and a .env file if present)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All tunable settings. Every field maps to an upper-case environment variable."""

    # LLM
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 4000

    # SEC EDGAR requires a descriptive User-Agent: "Your Name your.email@example.com"
    sec_user_agent: str = ""

    # Storage
    data_dir: Path = Path("data")
    vector_backend: str = "chroma"  # "chroma" or "memory"
    chroma_collection: str = "financial_research"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Verification
    verifier: str = "nli"  # "nli" or "lexical"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    entailment_threshold: float = 0.5
    min_support_rate: float = 0.8
    max_revisions: int = 1

    # Retrieval
    top_k: int = 4
    max_evidence: int = 12
    min_relevance: float = 0.2
    chunk_chars: int = 1200
    chunk_overlap: int = 200
    max_section_chars: int = 60_000

    # News
    news_days: int = 30
    news_limit: int = 15

    # Runtime
    offline: bool = False
    max_concurrent_runs: int = 2

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "http_cache"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, load_env_file: bool = True) -> Settings:
        if env is None:
            if load_env_file and load_dotenv is not None:
                load_dotenv()
            env = os.environ
        values: dict[str, object] = {}
        for f in fields(cls):
            raw = env.get(f.name.upper())
            if raw is None or raw == "":
                continue
            default = f.default
            if isinstance(default, bool):
                values[f.name] = _as_bool(raw)
            elif isinstance(default, int):
                values[f.name] = int(raw)
            elif isinstance(default, float):
                values[f.name] = float(raw)
            elif isinstance(default, Path):
                values[f.name] = Path(raw)
            else:
                values[f.name] = raw
        settings = cls(**values)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.vector_backend not in {"chroma", "memory"}:
            raise ValueError("VECTOR_BACKEND must be 'chroma' or 'memory'")
        if self.verifier not in {"nli", "lexical"}:
            raise ValueError("VERIFIER must be 'nli' or 'lexical'")
        if not 0 < self.entailment_threshold < 1:
            raise ValueError("ENTAILMENT_THRESHOLD must be between 0 and 1")
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_CHARS")
