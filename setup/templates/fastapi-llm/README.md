# AI API - FastAPI + LangGraph Template

A production-ready FastAPI application for serving LLM inference with LangGraph agents.

## Features

- 🚀 **FastAPI** - Modern, fast web framework
- 🦙 **Ollama/vLLM Support** - Multiple LLM backends
- 🔗 **LangGraph** - Stateful AI agents
- 📝 **OpenAI-compatible** - Easy integration
- 🔒 **Production-ready** - Health checks, logging, CORS

## Quick Start

### 1. Setup Environment

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your settings
```

### 3. Start Ollama

```bash
# Make sure Ollama is running
systemctl --user start ollama

# Pull a model
ollama pull qwen2.5:32b
```

### 4. Run the API

```bash
# Development
uv run uvicorn ai_api.main:app --reload

# Production
uv run uvicorn ai_api.main:app --host 0.0.0.0 --port 8080 --workers 4
```

## API Endpoints

### Health
- `GET /health` - Basic health check
- `GET /ready` - Readiness check (verifies LLM backend)

### Chat
- `POST /api/v1/chat/completions` - Chat completion
- `GET /api/v1/chat/models` - List available models

### Agents
- `POST /api/v1/agents/execute` - Execute an AI agent
- `GET /api/v1/agents/types` - List available agent types

## Usage Examples

### Chat Completion

```python
import httpx

response = httpx.post(
    "http://localhost:8080/api/v1/chat/completions",
    json={
        "messages": [
            {"role": "user", "content": "What is machine learning?"}
        ],
        "temperature": 0.7,
        "max_tokens": 500,
    }
)
print(response.json()["message"]["content"])
```

### Agent Execution

```python
import httpx

response = httpx.post(
    "http://localhost:8080/api/v1/agents/execute",
    json={
        "query": "Explain quantum computing",
        "agent_type": "research",
    }
)
print(response.json()["result"])
```

### Using curl

```bash
# Health check
curl http://localhost:8080/health

# Chat completion
curl -X POST http://localhost:8080/api/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Hello!"}]}'

# Execute agent
curl -X POST http://localhost:8080/api/v1/agents/execute \
    -H "Content-Type: application/json" \
    -d '{"query": "What is AI?", "agent_type": "research"}'
```

## Development

### Run Tests

```bash
uv run pytest
```

### Format Code

```bash
uv run ruff format .
uv run ruff check --fix .
```

### Type Checking

```bash
uv run mypy src
```

## Project Structure

```
.
├── src/
│   └── ai_api/
│       ├── __init__.py
│       ├── main.py          # FastAPI app
│       ├── config.py        # Settings
│       ├── routers/
│       │   ├── health.py    # Health endpoints
│       │   ├── chat.py      # Chat endpoints
│       │   └── agents.py    # Agent endpoints
│       └── agents/
│           └── research.py  # Research agent
├── tests/
├── pyproject.toml
├── .env.example
└── README.md
```

## Adding New Agents

1. Create a new file in `src/ai_api/agents/`
2. Define your state and nodes
3. Create a graph builder function
4. Register in `src/ai_api/routers/agents.py`

Example:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, END

class MyState(TypedDict):
    input: str
    output: str

def my_node(state: MyState) -> dict:
    # Your logic here
    return {"output": "result"}

def create_my_agent():
    workflow = StateGraph(MyState)
    workflow.add_node("process", my_node)
    workflow.set_entry_point("process")
    workflow.add_edge("process", END)
    return workflow.compile()
```

## License

MIT
