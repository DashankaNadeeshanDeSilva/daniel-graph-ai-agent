"""
Agent State Management for Daniel AI Agent.

This module defines the state structure used by the LangGraph agent,
including conversation history, memory context, and tool results.
"""

from typing import Dict, List, Optional, Any, TypedDict
from datetime import datetime
import json
from pydantic import BaseModel

class MessageState(BaseModel):
    """Represents a message in the conversation."""
    role: str  # user, assistant, system
    content: str
    timestamp: datetime = datetime.now()
    metadata: Dict[str, Any] = {}

class MemoryContext(BaseModel):
    """Context retrieved from graph memory."""
    relevant_memories: List[Dict[str, Any]] = []
    memory_summary: str = ""
    confidence_score: float = 0.0

class ToolContext(BaseModel):
    """Context from tool executions."""
    recent_tool_calls: List[Dict[str, Any]] = []
    tool_results: List[Dict[str, Any]] = []
    successful_patterns: List[Dict[str, Any]] = []

class GraphAgentState(TypedDict):
    """
    State structure for the LangGraph agent.
    This defines all the information that flows between nodes in the graph.
    """
    # Conversation history
    messages: List[MessageState]
    
    # Current user input
    user_input: str
    
    # Memory context from Neo4j
    memory_context: MemoryContext
    
    # Tool execution context
    tool_context: ToolContext
    
    # Agent's reasoning and planning
    reasoning: str
    plan: List[str]
    
    # Current step in execution
    current_step: str
    
    # Final response to user
    response: str
    
    # Metadata and tracking
    session_id: str
    turn_count: int
    total_tokens_used: int
    
    # Error handling
    errors: List[str]
    retry_count: int

def create_initial_state(user_input: str, session_id: str) -> GraphAgentState:
    """
    Create initial state for a new conversation turn.
    
    Args:
        user_input: The user's input message
        session_id: Unique session identifier
        
    Returns:
        Initial GraphAgentState
    """
    return GraphAgentState(
        messages=[],
        user_input=user_input,
        memory_context=MemoryContext(),
        tool_context=ToolContext(),
        reasoning="",
        plan=[],
        current_step="start",
        response="",
        session_id=session_id,
        turn_count=1,
        total_tokens_used=0,
        errors=[],
        retry_count=0
    )

def update_state_with_message(state: GraphAgentState, role: str, content: str, 
                             metadata: Dict[str, Any] = None) -> GraphAgentState:
    """
    Add a new message to the state.
    
    Args:
        state: Current state
        role: Message role (user, assistant, system)
        content: Message content
        metadata: Optional metadata
        
    Returns:
        Updated state
    """
    message = MessageState(
        role=role,
        content=content,
        metadata=metadata or {}
    )
    
    state["messages"].append(message)
    return state

def update_state_with_memory(state: GraphAgentState, memories: List[Dict[str, Any]], 
                           summary: str = "", confidence: float = 0.0) -> GraphAgentState:
    """
    Update state with memory context.
    
    Args:
        state: Current state
        memories: Relevant memories from graph
        summary: Summary of memory context
        confidence: Confidence score for memory relevance
        
    Returns:
        Updated state
    """
    state["memory_context"] = MemoryContext(
        relevant_memories=memories,
        memory_summary=summary,
        confidence_score=confidence
    )
    return state

def update_state_with_tools(state: GraphAgentState, tool_calls: List[Dict[str, Any]], 
                          tool_results: List[Dict[str, Any]]) -> GraphAgentState:
    """
    Update state with tool execution context.
    
    Args:
        state: Current state
        tool_calls: Recent tool calls made
        tool_results: Results from tool executions
        
    Returns:
        Updated state
    """
    state["tool_context"] = ToolContext(
        recent_tool_calls=tool_calls,
        tool_results=tool_results
    )
    return state

def add_error_to_state(state: GraphAgentState, error: str) -> GraphAgentState:
    """
    Add an error to the state.
    
    Args:
        state: Current state
        error: Error message
        
    Returns:
        Updated state
    """
    state["errors"].append(error)
    return state

def serialize_state_for_memory(state: GraphAgentState) -> Dict[str, Any]:
    """
    Serialize state for storage in memory.
    
    Args:
        state: Current state
        
    Returns:
        Serializable dictionary representation
    """
    return {
        "session_id": state["session_id"],
        "user_input": state["user_input"],
        "response": state["response"],
        "reasoning": state["reasoning"],
        "plan": state["plan"],
        "tool_calls": state["tool_context"].recent_tool_calls,
        "memory_used": len(state["memory_context"].relevant_memories),
        "turn_count": state["turn_count"],
        "timestamp": datetime.now().isoformat(),
        "errors": state["errors"]
    }
