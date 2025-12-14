"""Research Agent using LangGraph.

This agent performs a two-step research process:
1. Research: Gather information about the topic
2. Answer: Synthesize a comprehensive answer

Example usage:
    agent = create_research_agent()
    result = agent.invoke({"query": "What is quantum computing?"})
    print(result["answer"])
"""

from typing import TypedDict

from langchain_community.llms import Ollama
from langgraph.graph import StateGraph, END

from ai_api.config import settings


class ResearchState(TypedDict):
    """State for the research agent."""
    
    query: str
    research: str
    answer: str


def _get_llm() -> Ollama:
    """Get configured LLM instance."""
    return Ollama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.default_temperature,
    )


def research_node(state: ResearchState) -> dict:
    """
    Research node: Gathers information about the query.
    
    This node prompts the LLM to research the topic and
    provide detailed information.
    """
    llm = _get_llm()
    
    prompt = f"""You are a research assistant. Your task is to research the following topic 
and provide detailed, accurate information.

Topic: {state['query']}

Provide comprehensive research notes covering:
1. Key concepts and definitions
2. Important facts and figures
3. Recent developments (if applicable)
4. Different perspectives or viewpoints
5. Relevant examples

Research Notes:"""

    research = llm.invoke(prompt)
    
    return {"research": research}


def answer_node(state: ResearchState) -> dict:
    """
    Answer node: Synthesizes a final answer from research.
    
    This node takes the research and creates a well-structured,
    comprehensive answer to the original query.
    """
    llm = _get_llm()
    
    prompt = f"""You are an expert assistant. Based on the following research notes, 
provide a comprehensive, well-structured answer to the user's question.

User's Question: {state['query']}

Research Notes:
{state['research']}

Provide a clear, accurate, and helpful answer. Structure your response with:
1. A brief introduction
2. Main points with explanations
3. A concise conclusion

Answer:"""

    answer = llm.invoke(prompt)
    
    return {"answer": answer}


def create_research_agent() -> StateGraph:
    """
    Create the research agent graph.
    
    Graph structure:
        START -> research -> answer -> END
    
    Returns:
        Compiled LangGraph StateGraph
    """
    # Create the graph
    workflow = StateGraph(ResearchState)
    
    # Add nodes
    workflow.add_node("research", research_node)
    workflow.add_node("answer", answer_node)
    
    # Set entry point
    workflow.set_entry_point("research")
    
    # Add edges
    workflow.add_edge("research", "answer")
    workflow.add_edge("answer", END)
    
    # Compile and return
    return workflow.compile()


# Example usage and testing
if __name__ == "__main__":
    # Create agent
    agent = create_research_agent()
    
    # Test query
    test_query = "Explain how transformer neural networks work"
    
    print(f"Query: {test_query}")
    print("-" * 50)
    
    # Run agent
    result = agent.invoke({
        "query": test_query,
        "research": "",
        "answer": "",
    })
    
    print("\nResearch:")
    print(result["research"][:500] + "...")
    print("\nAnswer:")
    print(result["answer"])
