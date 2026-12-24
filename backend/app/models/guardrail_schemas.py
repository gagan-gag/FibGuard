from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


PolicyName = Literal["permissive", "balanced", "strict"]
Decision = Literal["ALLOW", "REVIEW", "BLOCK"]


class GuardrailRequestBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    prompt: str = Field(min_length=1, max_length=10000)
    policy_name: PolicyName = "balanced"
    top_k: int = Field(default=3, ge=1, le=10, strict=True)


class GuardedGenerateRequest(GuardrailRequestBase):
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )
    temperature: float = Field(default=0.3, ge=0, le=2)
    max_tokens: int = Field(
        default=512,
        ge=32,
        le=4096,
        strict=True,
    )


class GuardedEvaluateRequest(GuardrailRequestBase):
    response: str = Field(min_length=1, max_length=20000)


class SecurityScanRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    text: str = Field(min_length=1, max_length=20000)
    policy_name: PolicyName = "balanced"
    stage: Literal["input", "response"] = "input"


class GuardrailStageReport(BaseModel):
    permitted: bool
    policy: dict
    original_policy: dict
    redaction_applied: bool
    latency_ms: float = Field(ge=0)


class GuardrailLatency(BaseModel):
    input_guardrails_ms: float | None = None
    inference_ms: float | None = None
    output_guardrails_ms: float | None = None
    evaluation_ms: float | None = None
    total_ms: float = Field(ge=0)


class GuardrailResponse(BaseModel):
    request_id: str
    orchestrator_version: str
    mode: Literal["built_in", "gateway"]
    model: str
    policy: PolicyName

    status: Literal[
        "COMPLETED",
        "INPUT_RESTRICTED",
        "OUTPUT_RESTRICTED",
        "EVALUATION_RESTRICTED",
        "MODEL_ERROR",
    ]

    decision: Decision
    message: str
    release_allowed: bool
    response: str | None = None
    model_called: bool

    input_guardrails: GuardrailStageReport | None = None
    output_guardrails: GuardrailStageReport | None = None
    final_policy: dict | None = None

    latency: GuardrailLatency
    evaluated_at: str


class SecurityScanResponse(BaseModel):
    policy_name: PolicyName
    stage: Literal["input", "response"]
    decision: Decision
    permitted: bool
    redaction_applied: bool
    policy: dict
    original_policy: dict
    latency_ms: float
    evaluated_at: str


class PolicySummary(BaseModel):
    name: str
    version: str
    description: str


class PolicyListResponse(BaseModel):
    count: int
    policies: list[PolicySummary]
