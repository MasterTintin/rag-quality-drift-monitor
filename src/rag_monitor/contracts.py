from datetime import date
from typing import Literal
from pydantic import BaseModel, AwareDatetime, Field


class RetrievedChunk(BaseModel):
    doc_id: str
    source_doc_hash: str
    score: float
    rank: int


class LogRecord(BaseModel):
    record_id: str
    run_id: str
    source: Literal["replay", "traffic"]
    timestamp: AwareDatetime
    query: str
    answer: str
    retrieved: list[RetrievedChunk]
    shadow_retrieved: list[RetrievedChunk] | None = None
    latency_ms: float
    app_version: str
    generator_model: str
    prompt_hash: str
    top_k: int
    embedding_model: str
    corpus_snapshot_hash: str
    query_embedding: list[float] | None = None


class Assertion(BaseModel):
    kind: Literal["substring", "regex"]
    pattern: str
    description: str


class GoldenItem(BaseModel):
    id: str
    stratum: Literal["direct", "synthesis", "conditional", "trap"]
    question: str
    expected_behavior: Literal["answer", "refuse"]
    required_doc_ids: list[str] = Field(default_factory=list)
    source_doc_hashes: dict[str, str] = Field(default_factory=dict)
    effective_date: date
    must_include: list[Assertion] = Field(default_factory=list)
    must_not_claim: list[Assertion] = Field(default_factory=list)
    notes: str = ""