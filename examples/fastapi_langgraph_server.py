"""
FastAPI server with LangGraph for stateful agent workflows
Example showing tool calling and streaming responses
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
import uvicorn


# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# For local models, use OpenAI-compatible API (e.g., vLLM)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")


# State definition for LangGraph
class AgentState(BaseModel):
    messages: List[BaseMessage] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)


# Request/Response models
class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    stream: Optional[bool] = Field(False, description="Stream responses")
    use_tools: Optional[bool] = Field(True, description="Enable tool calling")


class ChatResponse(BaseModel):
    message: str
    tool_calls: Optional[List[Dict[str, Any]]] = None


# Initialize LLM
llm = ChatOpenAI(
    model="gpt-3.5-turbo",  # Change to your local model name
    base_url=OPENAI_BASE_URL,
    temperature=0.7,
    streaming=True,
)

# Initialize tools
search_tool = DuckDuckGoSearchRun()
tools = [search_tool]
llm_with_tools = llm.bind_tools(tools)


# Define graph nodes
def agent_node(state: AgentState) -> AgentState:
    """Main agent node that processes messages"""
    messages = state.messages
    
    # Get response from LLM
    response = llm_with_tools.invoke(messages)
    
    # Add AI message to state
    state.messages.append(response)
    
    return state


def tool_node(state: AgentState) -> AgentState:
    """Execute tool calls"""
    last_message = state.messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_results = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_input = tool_call["args"]
            
            # Execute tool
            if tool_name == "duckduckgo_search":
                result = search_tool.invoke(tool_input)
                tool_results.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "output": result,
                })
        
        state.tool_results.extend(tool_results)
        
        # Add tool results as messages
        for result in tool_results:
            state.messages.append(
                HumanMessage(content=f"Tool {result['tool']} returned: {result['output']}")
            )
    
    return state


def should_continue(state: AgentState) -> str:
    """Determine if we should continue or end"""
    last_message = state.messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


# Build graph
workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "end": END,
    },
)
workflow.add_edge("tools", "agent")

# Compile graph
app_graph = workflow.compile()


# FastAPI app
app = FastAPI(
    title="LangGraph Agent API",
    description="Stateful AI agent with tool calling",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with agent (non-streaming)"""
    initial_state = AgentState(
        messages=[HumanMessage(content=request.message)]
    )
    
    # Run graph
    final_state = app_graph.invoke(initial_state)
    
    # Get last AI message
    last_ai_message = None
    tool_calls = None
    
    for msg in reversed(final_state.messages):
        if isinstance(msg, AIMessage):
            last_ai_message = msg
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_calls = msg.tool_calls
            break
    
    if not last_ai_message:
        raise HTTPException(status_code=500, detail="No response generated")
    
    return ChatResponse(
        message=last_ai_message.content,
        tool_calls=tool_calls,
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Chat with agent (streaming)"""
    if not request.stream:
        return await chat(request)
    
    initial_state = AgentState(
        messages=[HumanMessage(content=request.message)]
    )
    
    async def generate():
        async for event in app_graph.astream(initial_state):
            # Stream intermediate states
            if "agent" in event:
                agent_state = event["agent"]
                last_msg = agent_state.messages[-1]
                if isinstance(last_msg, AIMessage):
                    yield f"data: {last_msg.content}\n\n"
        
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(
        "fastapi_langgraph_server:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
    )
