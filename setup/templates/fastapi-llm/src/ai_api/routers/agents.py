"""LangGraph Agent endpoints."""

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_api.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


class AgentRequest(BaseModel):
    """Agent execution request."""
    
    query: str = Field(..., description="The user's query or task")
    agent_type: str = Field(default="research", description="Type of agent to use")
    context: Optional[dict[str, Any]] = Field(default=None, description="Additional context")


class AgentResponse(BaseModel):
    """Agent execution response."""
    
    query: str
    agent_type: str
    result: str
    steps: list[dict[str, Any]]
    metadata: dict[str, Any]


# Lazy import LangGraph components to avoid import errors if not installed
def _get_research_agent():
    """Get or create the research agent."""
    from ai_api.agents.research import create_research_agent
    return create_research_agent()


@router.post("/execute", response_model=AgentResponse)
async def execute_agent(request: AgentRequest) -> AgentResponse:
    """
    Execute an AI agent.
    
    Available agent types:
    - research: Researches a topic and provides a comprehensive answer
    """
    try:
        if request.agent_type == "research":
            agent = _get_research_agent()
            
            # Execute the agent
            initial_state = {
                "query": request.query,
                "research": "",
                "answer": "",
            }
            
            # Run the graph
            result = agent.invoke(initial_state)
            
            return AgentResponse(
                query=request.query,
                agent_type=request.agent_type,
                result=result.get("answer", ""),
                steps=[
                    {"step": "research", "output": result.get("research", "")[:500] + "..."},
                    {"step": "answer", "output": result.get("answer", "")[:500] + "..."},
                ],
                metadata={
                    "model": settings.ollama_model,
                    "backend": settings.llm_backend,
                },
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown agent type: {request.agent_type}"
            )
            
    except ImportError as e:
        logger.error(f"LangGraph not installed: {e}")
        raise HTTPException(
            status_code=500,
            detail="LangGraph dependencies not installed"
        )
    except Exception as e:
        logger.exception("Agent execution error")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/types")
async def list_agent_types() -> dict:
    """List available agent types."""
    return {
        "agents": [
            {
                "type": "research",
                "description": "Researches a topic and provides a comprehensive answer",
                "example_query": "What are the latest developments in quantum computing?",
            },
        ]
    }
