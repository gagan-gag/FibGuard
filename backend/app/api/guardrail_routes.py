import logging

from dataclasses import fields

from fastapi import APIRouter, HTTPException

from app.core.config import settings

from app.core.guardrail_policy import (
    get_policy,
    list_policies,
)

from app.models.guardrail_schemas import (
    GuardedGenerateRequest,
    GuardedEvaluateRequest,
    GuardrailResponse,
    SecurityScanRequest,
    SecurityScanResponse,
    PolicyListResponse,
)

from app.services.guardrails.guardrail_orchestrator import (
    guardrail_orchestrator,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix=f"{settings.API_PREFIX}/guardrails",
    tags=["Runtime Guardrails"],
)


async def execute_guardrails(**kwargs):
    try:
        result = await guardrail_orchestrator.execute(**kwargs)

        if (
            result.get("decision") != "ALLOW"
            or result.get("status") != "COMPLETED"
            or result.get("release_allowed") is not True
            or not isinstance(result.get("response"), str)
            or not result["response"].strip()
        ):
            result["response"] = None
            result["release_allowed"] = False

        return GuardrailResponse(**result)

    except Exception:
        logger.error("Runtime guardrail execution failed.")

        raise HTTPException(
            status_code=500,
            detail="Guardrail execution failed. No response was released.",
        ) from None


@router.post(
    "/generate",
    response_model=GuardrailResponse,
    summary="Generate an AI response with runtime guardrails",
)
async def guarded_generate(request: GuardedGenerateRequest):
    return await execute_guardrails(
        prompt=request.prompt,
        model=request.model or settings.DEFAULT_MODEL,
        policy_name=request.policy_name,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        verify_facts=True,
        top_k=request.top_k,
    )


@router.post(
    "/evaluate",
    response_model=GuardrailResponse,
    summary="Evaluate an external AI-generated response",
)
async def guarded_evaluate(request: GuardedEvaluateRequest):
    return await execute_guardrails(
        prompt=request.prompt,
        external_response=request.response,
        model=settings.DEFAULT_MODEL,
        policy_name=request.policy_name,
        verify_facts=True,
        top_k=request.top_k,
    )


@router.post(
    "/scan",
    response_model=SecurityScanResponse,
    summary="Scan text for security risks",
)
async def scan_security(request: SecurityScanRequest):

    if request.stage == "input" and len(request.text) > 10000:
        raise HTTPException(
            status_code=422,
            detail="Input text exceeds 10000 characters.",
        )

    try:
        result = await guardrail_orchestrator.inspect_security(
            text=request.text,
            policy_name=request.policy_name,
            stage=request.stage,
        )

        decision = (
            "ALLOW"
            if result["permitted"]
            else guardrail_orchestrator.restricted_decision(
                result["policy"]
            )
        )

        return SecurityScanResponse(
            policy_name=request.policy_name,
            stage=request.stage,
            decision=decision,
            permitted=result["permitted"],
            redaction_applied=result["redaction_applied"],
            policy=result["policy"],
            original_policy=result["original_policy"],
            latency_ms=result["latency_ms"],
            evaluated_at=guardrail_orchestrator.utc_now(),
        )

    except Exception:
        logger.error("Standalone security scan failed.")

        raise HTTPException(
            status_code=500,
            detail="Security scan failed.",
        ) from None


@router.get(
    "/policies",
    response_model=PolicyListResponse,
)
async def get_available_policies():
    policies = list_policies()

    return PolicyListResponse(
        count=len(policies),
        policies=policies,
    )


@router.get("/policies/{name}")
async def get_policy_configuration(name: str):
    try:
        policy = get_policy(name)

    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Guardrail policy not found.",
        ) from None

    configuration = {}

    for field in fields(policy):
        value = getattr(policy, field.name)

        if field.name == "weights":
            value = dict(value)

        elif isinstance(value, tuple):
            value = list(value)

        configuration[field.name] = value

    return configuration
