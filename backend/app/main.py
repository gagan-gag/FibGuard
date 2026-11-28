
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.routes import router
from app.services.storage_service import storage_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage_service.initialize_database()

    print("=" * 55)
    print("                 FIBGUARD")
    print("       AI EVALUATION & RUNTIME GUARDRAILS")
    print("=" * 55)
    print(f"Application: {settings.APP_NAME}")
    print(f"Version: {settings.APP_VERSION}")
    print(f"Default Model: {settings.DEFAULT_MODEL}")
    print("Database: SQLite")
    print("=" * 55)

    yield

    print("FibGuard shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "FibGuard is an AI evaluation and runtime guardrails "
        "platform for testing, evaluating and monitoring "
        "AI-generated responses."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to FibGuard",
        "version": settings.APP_VERSION,
        "documentation": "/docs",
        "api": settings.API_PREFIX
    }
