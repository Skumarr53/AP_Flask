"""Chat completion endpoints."""

import logging
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_api.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


class Message(BaseModel):
    """Chat message."""
    
    role: str = Field(..., description="Role: 'user', 'assistant', or 'system'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat completion request."""
    
    messages: list[Message] = Field(..., description="List of messages")
    model: Optional[str] = Field(None, description="Model to use")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    stream: bool = Field(default=False, description="Enable streaming")


class ChatResponse(BaseModel):
    """Chat completion response."""
    
    id: str
    model: str
    message: Message
    usage: dict


class TokenUsage(BaseModel):
    """Token usage information."""
    
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@router.post("/completions", response_model=ChatResponse)
async def chat_completion(request: ChatRequest) -> ChatResponse:
    """
    Generate a chat completion.
    
    This endpoint provides an OpenAI-compatible chat completion interface
    backed by your local LLM (Ollama/vLLM).
    """
    model = request.model or settings.ollama_model
    
    # Convert messages to prompt (simple approach for Ollama)
    prompt = _messages_to_prompt(request.messages)
    
    try:
        async with httpx.AsyncClient() as client:
            if settings.llm_backend == "ollama":
                response = await _ollama_generate(client, model, prompt, request)
            elif settings.llm_backend == "vllm":
                response = await _vllm_generate(client, model, request)
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Unknown LLM backend: {settings.llm_backend}"
                )
        
        return response
        
    except httpx.TimeoutException:
        logger.error("LLM request timed out")
        raise HTTPException(status_code=504, detail="LLM request timed out")
    except httpx.ConnectError:
        logger.error("Cannot connect to LLM backend")
        raise HTTPException(status_code=503, detail="LLM backend unavailable")
    except Exception as e:
        logger.exception("Chat completion error")
        raise HTTPException(status_code=500, detail=str(e))


def _messages_to_prompt(messages: list[Message]) -> str:
    """Convert chat messages to a single prompt string."""
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"System: {msg.content}")
        elif msg.role == "user":
            parts.append(f"User: {msg.content}")
        elif msg.role == "assistant":
            parts.append(f"Assistant: {msg.content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


async def _ollama_generate(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    request: ChatRequest,
) -> ChatResponse:
    """Generate completion using Ollama."""
    response = await client.post(
        f"{settings.ollama_base_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        },
        timeout=settings.default_timeout,
    )
    
    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"Ollama error: {response.text}"
        )
    
    data = response.json()
    
    return ChatResponse(
        id=f"chat-{data.get('created_at', 'unknown')}",
        model=model,
        message=Message(role="assistant", content=data["response"]),
        usage={
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    )


async def _vllm_generate(
    client: httpx.AsyncClient,
    model: str,
    request: ChatRequest,
) -> ChatResponse:
    """Generate completion using vLLM OpenAI-compatible API."""
    response = await client.post(
        f"{settings.vllm_base_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        },
        timeout=settings.default_timeout,
    )
    
    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"vLLM error: {response.text}"
        )
    
    data = response.json()
    choice = data["choices"][0]
    
    return ChatResponse(
        id=data["id"],
        model=data["model"],
        message=Message(
            role=choice["message"]["role"],
            content=choice["message"]["content"],
        ),
        usage=data.get("usage", {}),
    )


@router.get("/models")
async def list_models() -> dict:
    """List available models."""
    try:
        async with httpx.AsyncClient() as client:
            if settings.llm_backend == "ollama":
                response = await client.get(
                    f"{settings.ollama_base_url}/api/tags",
                    timeout=10.0,
                )
                if response.status_code == 200:
                    data = response.json()
                    return {
                        "backend": "ollama",
                        "models": [m["name"] for m in data.get("models", [])],
                    }
            elif settings.llm_backend == "vllm":
                response = await client.get(
                    f"{settings.vllm_base_url}/v1/models",
                    timeout=10.0,
                )
                if response.status_code == 200:
                    data = response.json()
                    return {
                        "backend": "vllm",
                        "models": [m["id"] for m in data.get("data", [])],
                    }
        
        return {"backend": settings.llm_backend, "models": []}
        
    except Exception as e:
        logger.exception("Error listing models")
        raise HTTPException(status_code=500, detail=str(e))
