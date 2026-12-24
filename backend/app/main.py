from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.routes import router
from app.api.guardrail_routes import router as guardrail_router
from app.services.storage_service import storage_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage_service.initialize_database()

    print("=" * 60)
    print("                     FIBGUARD")
    print("          AI EVALUATION & RUNTIME GUARDRAILS")
    print("=" * 60)
    print(f"Application: {settings.APP_NAME}")
    print(f"Version: {settings.APP_VERSION}")
    print(f"Default Model: {settings.DEFAULT_MODEL}")
    print("Database: SQLite")
    print("Runtime Guardrails: Enabled")
    print("Available Policies: permissive, balanced, strict")
    print("=" * 60)

    yield

    print("FibGuard shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "FibGuard is an AI evaluation and runtime guardrails "
        "platform for testing, evaluating, securing and "
        "monitoring AI-generated responses. "
        "Legacy endpoints are intended for local diagnostics."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
):
    prefix = f"{settings.API_PREFIX}/guardrails"

    if request.url.path.startswith(prefix + "/"):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Invalid guardrail request. Check the API schema."
            },
        )

    return await request_validation_exception_handler(
        request,
        exc,
    )


app.include_router(router)
app.include_router(guardrail_router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to FibGuard",
        "version": settings.APP_VERSION,
        "documentation": "/docs",
        "api": settings.API_PREFIX,
        "runtime_guardrails": {
            "enabled": True,
            "base_url": f"{settings.API_PREFIX}/guardrails",
            "default_policy": "balanced",
            "supported_policies": [
                "permissive",
                "balanced",
                "strict",
            ],
        },
    }
