
from typing import Literal, Optional

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000
    )

    system_prompt: Optional[str] = None
    model: Optional[str] = None

    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0
    )

    max_tokens: int = Field(
        default=512,
        ge=32,
        le=4096
    )


class EvaluationRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    response: str = Field(..., min_length=1)
    model: Optional[str] = None


class EvaluationReport(BaseModel):
    quality_score: float
    status: Literal["PASS", "REVIEW", "FAIL"]
    checks: dict[str, float]
    flags: list[str]
    explanation: list[str]
    evaluated_at: str


class GenerateResponse(BaseModel):
    request_id: str
    model: str
    prompt: str
    response: str
    latency_ms: float
    evaluation: EvaluationReport


class ModelInfo(BaseModel):
    name: str
    size: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    application: str
    version: str
    ollama_connected: bool
    default_model: str


# ---------------- FACT VERIFICATION SCHEMAS ----------------

class FactVerificationRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000
    )

    response: str = Field(
        ...,
        min_length=1,
        max_length=20000
    )

    model: Optional[str] = None

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )


class EvidenceReference(BaseModel):
    chunk_id: int
    document_id: str
    filename: str
    relative_path: str
    content: str
    retrieval_score: float
    is_cited: bool


class ClaimVerification(BaseModel):
    claim: str

    verdict: Literal[
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT_EVIDENCE"
    ]

    reasoning: str

    confidence: float = Field(ge=0.0, le=1.0)

    confidence_note: str

    evidence: list[EvidenceReference]


class FactVerificationResponse(BaseModel):
    model: str

    status: Literal["PASS", "REVIEW", "FAIL"]

    total_claims: int
    supported_count: int
    contradicted_count: int
    insufficient_count: int

    risk_score: float = Field(ge=0.0, le=100.0)

    risk_score_note: str

    claims: list[ClaimVerification]

    evaluated_at: str

    disclaimer: str
