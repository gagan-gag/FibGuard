
import time

from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings

from app.models.schemas import (
    GenerateRequest,
    GenerateResponse,
    EvaluationRequest,
    EvaluationReport,
    HealthResponse,
    ModelInfo,
    FactVerificationRequest,
    FactVerificationResponse,
)

from app.services.ollama_service import ollama_service

from app.services.evaluation_service import (
    evaluation_service
)

from app.services.storage_service import (
    storage_service
)

from app.services.evidence.fact_verification_service import (
    fact_verification_service,
    FactVerificationError,
)


router = APIRouter(
    prefix=settings.API_PREFIX,
    tags=["FibGuard"]
)


@router.get("/health", response_model=HealthResponse)
async def health_check():

    connected = await ollama_service.check_connection()

    return HealthResponse(
        status="healthy" if connected else "degraded",
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        ollama_connected=connected,
        default_model=settings.DEFAULT_MODEL
    )


@router.get("/models", response_model=list[ModelInfo])
async def get_models():

    try:
        models = await ollama_service.list_models()
        return models

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@router.post(
    "/generate",
    response_model=GenerateResponse
)
async def generate_response(
    request: GenerateRequest
):

    model = request.model or settings.DEFAULT_MODEL

    start_time = time.perf_counter()

    try:

        response = await ollama_service.generate(
            prompt=request.prompt,
            model=model,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        report = evaluation_service.evaluate(
            prompt=request.prompt,
            response=response
        )

        request_id = storage_service.save_evaluation(
            prompt=request.prompt,
            model=model,
            response=response,
            report=report,
            latency_ms=latency_ms
        )

        return GenerateResponse(
            request_id=request_id,
            model=model,
            prompt=request.prompt,
            response=response,
            latency_ms=latency_ms,
            evaluation=EvaluationReport(**report)
        )

    except RuntimeError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


@router.post(
    "/evaluate",
    response_model=EvaluationReport
)
async def evaluate_response(
    request: EvaluationRequest
):

    report = evaluation_service.evaluate(
        prompt=request.prompt,
        response=request.response
    )

    model = request.model or "external-agent"

    storage_service.save_evaluation(
        prompt=request.prompt,
        model=model,
        response=request.response,
        report=report,
        latency_ms=0.0
    )

    return EvaluationReport(**report)


@router.post(
    "/verify",
    response_model=FactVerificationResponse
)
async def verify_factual_claims(
    request: FactVerificationRequest
):

    try:

        report = await fact_verification_service.verify(
            prompt=request.prompt,
            response=request.response,
            model=request.model,
            top_k=request.top_k
        )

        return FactVerificationResponse(**report)

    except FactVerificationError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc)
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )


@router.get("/evaluations")
async def evaluation_history(
    limit: int = Query(default=20, ge=1, le=100)
):

    evaluations = storage_service.get_evaluations(
        limit=limit
    )

    return {
        "count": len(evaluations),
        "evaluations": evaluations
    }
