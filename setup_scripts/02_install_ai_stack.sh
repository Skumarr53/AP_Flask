#!/bin/bash
# Install AI/ML Python Stack
# Run this after initial system setup

set -e

echo "=== Installing AI/ML Python Stack ==="

# Ensure uv is in PATH
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Set Python version
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"

echo "Installing PyTorch with CUDA 12.1..."
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing core ML libraries..."
uv pip install \
    transformers \
    accelerate \
    sentencepiece \
    protobuf \
    safetensors \
    huggingface-hub \
    datasets

echo "Installing LLM inference engines..."
# llama-cpp-python with CUDA support
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121

# vLLM for production serving
uv pip install vllm

echo "Installing API frameworks..."
uv pip install \
    fastapi \
    uvicorn[standard] \
    pydantic \
    pydantic-settings \
    httpx \
    aiohttp

echo "Installing LangChain/LangGraph..."
uv pip install \
    langchain \
    langchain-community \
    langgraph \
    langchain-core

echo "Installing development tools..."
uv pip install \
    jupyter \
    ipython \
    ruff \
    mypy \
    pytest \
    pytest-asyncio \
    python-dotenv

echo "Installing monitoring tools..."
uv pip install \
    prometheus-client \
    opentelemetry-api \
    opentelemetry-sdk \
    wandb

echo ""
echo "=== AI Stack Installation Complete! ==="
echo ""
echo "Test your installation:"
echo "  python -c 'import torch; print(torch.cuda.is_available())'"
echo "  python -c 'import transformers; print(transformers.__version__)'"
