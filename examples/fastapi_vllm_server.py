"""
FastAPI server with vLLM backend for LLM inference
Production-ready example with error handling and monitoring
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import os
import uvicorn
from typing import Optional, List
import asyncio

# vLLM imports
try:
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
except ImportError:
    print("Warning: vLLM not installed. Install with: uv pip install vllm")
    LLM = None
    AsyncLLMEngine = None


# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "/data/models/llama-2-7b-chat-hf")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.9"))


# Request/Response models
class ChatMessage(BaseModel):
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., description="Chat messages")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(None, ge=1, le=4096, description="Maximum tokens to generate")
    stream: Optional[bool] = Field(False, description="Stream responses")


class ChatResponse(BaseModel):
    message: str
    finish_reason: str
    tokens_generated: int


# Global engine variable
engine: Optional[AsyncLLMEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic"""
    global engine
    
    if AsyncLLMEngine is None:
        raise RuntimeError("vLLM not installed. Cannot start server.")
    
    print(f"Loading model from {MODEL_PATH}...")
    
    # Initialize async engine
    engine_args = AsyncEngineArgs(
        model=MODEL_PATH,
        tensor_parallel_size=int(os.getenv("TENSOR_PARALLEL_SIZE", "1")),
        gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.9")),
        trust_remote_code=True,
    )
    
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    print("Model loaded successfully!")
    
    yield
    
    # Cleanup
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="LLM Inference API",
    description="Production LLM inference server using vLLM",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": engine is not None,
    }


@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": [MODEL_PATH],
        "current_model": MODEL_PATH,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat completion endpoint (non-streaming)"""
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Format messages as prompt
    prompt = _format_messages(request.messages)
    
    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=request.temperature or TEMPERATURE,
        max_tokens=request.max_tokens or MAX_TOKENS,
        top_p=TOP_P,
    )
    
    # Generate
    request_id = f"req_{id(request)}"
    results = []
    
    async for request_output in engine.generate(prompt, sampling_params, request_id):
        results.append(request_output)
    
    if not results:
        raise HTTPException(status_code=500, detail="No output generated")
    
    final_output = results[-1]
    generated_text = final_output.outputs[0].text
    
    return ChatResponse(
        message=generated_text,
        finish_reason=final_output.outputs[0].finish_reason,
        tokens_generated=len(final_output.outputs[0].token_ids),
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Chat completion endpoint (streaming)"""
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.stream:
        # Fallback to non-streaming
        return await chat(request)
    
    prompt = _format_messages(request.messages)
    sampling_params = SamplingParams(
        temperature=request.temperature or TEMPERATURE,
        max_tokens=request.max_tokens or MAX_TOKENS,
        top_p=TOP_P,
    )
    
    request_id = f"req_{id(request)}"
    
    async def generate():
        async for request_output in engine.generate(prompt, sampling_params, request_id):
            if request_output.outputs:
                text = request_output.outputs[0].text
                yield f"data: {text}\n\n"
        
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")


def _format_messages(messages: List[ChatMessage]) -> str:
    """Format chat messages into a prompt string"""
    # Simple formatting - adjust based on your model's chat template
    formatted = ""
    for msg in messages:
        if msg.role == "user":
            formatted += f"User: {msg.content}\n\n"
        elif msg.role == "assistant":
            formatted += f"Assistant: {msg.content}\n\n"
    
    formatted += "Assistant: "
    return formatted


if __name__ == "__main__":
    uvicorn.run(
        "fastapi_vllm_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set to True for development
        workers=1,  # vLLM manages its own workers
    )
