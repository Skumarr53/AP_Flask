"""Health check endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    version: str


class ReadinessResponse(BaseModel):
    """Readiness check response."""
    
    ready: bool
    llm_backend: str
    llm_available: bool


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Basic health check endpoint."""
    from ai_api.config import settings
    
    return HealthResponse(
        status="healthy",
        version=settings.api_version,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check() -> ReadinessResponse:
    """Readiness check - verifies LLM backend is available."""
    import httpx
    from ai_api.config import settings
    
    llm_available = False
    
    try:
        async with httpx.AsyncClient() as client:
            if settings.llm_backend == "ollama":
                response = await client.get(
                    f"{settings.ollama_base_url}/api/tags",
                    timeout=5.0,
                )
                llm_available = response.status_code == 200
            elif settings.llm_backend == "vllm":
                response = await client.get(
                    f"{settings.vllm_base_url}/health",
                    timeout=5.0,
                )
                llm_available = response.status_code == 200
    except Exception:
        llm_available = False
    
    return ReadinessResponse(
        ready=llm_available,
        llm_backend=settings.llm_backend,
        llm_available=llm_available,
    )
