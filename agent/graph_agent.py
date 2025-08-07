"""
LangGraph-based Agent Implementation for Daniel AI.

This module implements the main agent workflow using LangGraph,
integrating memory retrieval, reasoning, tool usage, and response generation.
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import uuid

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import create_react_agent
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .state import GraphAgentState, create_initial_state, update_state_with_memory, serialize_state_for_memory
from ..memory import GraphMemoryManager
from ..tools import ToolManager, web_search_tool, calculator_tool
from ..config import config

logger = logging.getLogger(__name__)

class DanielGraphAgent:
    """
    Main graph-based AI agent using LangGraph for orchestration.
    
    The agent follows this workflow:
    1. Retrieve relevant memories from Neo4j
    2. Analyze input and create reasoning plan
    3. Execute tools if needed
    4. Generate response
    5. Store new memories and update graph
    """
    
    def __init__(self):
        self.memory_manager = GraphMemoryManager()
        self.tool_manager = ToolManager()
        self.llm = self._create_llm()
        self.graph = self._create_graph()
        logger.info("Daniel Graph Agent initialized")
    
    def _create_llm(self):
        """Create the language model based on configuration."""
        model_config = config.get_model_config()
        
        if config.llm.default_model.startswith("openai:"):
            return ChatOpenAI(
                model=model_config["model"],
                api_key=model_config["api_key"],
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"]
            )
        elif config.llm.default_model.startswith("anthropic:"):
            return ChatAnthropic(
                model=model_config["model"],
                api_key=model_config["api_key"],
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"]
            )
        else:
            raise ValueError(f"Unsupported model: {config.llm.default_model}")
    
    def _create_tools(self) -> List[Tool]:
        """Create LangChain tools for the agent."""
        tools = [
            Tool(
                name="web_search",
                description="Search the web for current information using DuckDuckGo. Use when you need recent information that might not be in your knowledge base.",
                func=web_search_tool
            ),
            Tool(
                name="calculator",
                description="Perform mathematical calculations. Use for any mathematical expressions or computations.",
                func=calculator_tool
            )
        ]
        return tools
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow."""
        # Create the state graph
        workflow = StateGraph(GraphAgentState)
        
        # Define the workflow nodes
        workflow.add_node("retrieve_memory", self._retrieve_memory_node)
        workflow.add_node("analyze_and_plan", self._analyze_and_plan_node)  
        workflow.add_node("execute_tools", self._execute_tools_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("store_memory", self._store_memory_node)
        
        # Define the workflow edges
        workflow.add_edge(START, "retrieve_memory")
        workflow.add_edge("retrieve_memory", "analyze_and_plan")
        workflow.add_conditional_edges(
            "analyze_and_plan",
            self._should_use_tools,
            {
                "use_tools": "execute_tools",
                "no_tools": "generate_response"
            }
        )
        workflow.add_edge("execute_tools", "generate_response")
        workflow.add_edge("generate_response", "store_memory")
        workflow.add_edge("store_memory", END)
        
        return workflow.compile()
    
    def _retrieve_memory_node(self, state: GraphAgentState) -> GraphAgentState:
        """Retrieve relevant memories from the graph database."""
        logger.info("Retrieving relevant memories")
        
        user_input = state["user_input"]
        
        try:
            # Search for relevant memories
            memories = self.memory_manager.retrieve_related_memories(
                query=user_input,
                limit=10
            )
            
            # Create memory summary
            if memories:
                memory_summary = self._create_memory_summary(memories)
                confidence = min(1.0, len(memories) / 5.0)  # Simple confidence scoring
            else:
                memory_summary = "No directly relevant memories found."
                confidence = 0.0
            
            # Update state with memory context
            state = update_state_with_memory(state, memories, memory_summary, confidence)
            
            logger.info(f"Retrieved {len(memories)} relevant memories")
            
        except Exception as e:
            logger.error(f"Memory retrieval failed: {e}")
            state["errors"].append(f"Memory retrieval error: {str(e)}")
        
        return state
    
    def _analyze_and_plan_node(self, state: GraphAgentState) -> GraphAgentState:
        """Analyze the input and create a reasoning plan."""
        logger.info("Analyzing input and creating plan")
        
        user_input = state["user_input"]
        memory_context = state["memory_context"].memory_summary
        
        # Create analysis prompt
        analysis_prompt = f"""
        You are Daniel, an intelligent AI agent with access to a dynamic graph memory and various tools.
        
        User Input: {user_input}
        
        Memory Context: {memory_context}
        
        Available Tools:
        - web_search: Search the web for current information
        - calculator: Perform mathematical calculations
        
        Based on the input and context:
        1. Analyze what the user is asking for
        2. Determine if you need to use any tools
        3. Create a step-by-step plan to address the user's request
        4. Consider what information might be useful to remember for future interactions
        
        Provide your reasoning and plan in a structured format.
        """
        
        try:
            messages = [SystemMessage(content=analysis_prompt)]
            response = self.llm.invoke(messages)
            
            state["reasoning"] = response.content
            
            # Extract plan steps (simplified - in production, use structured output)
            plan_steps = self._extract_plan_steps(response.content)
            state["plan"] = plan_steps
            
            logger.info(f"Created plan with {len(plan_steps)} steps")
            
        except Exception as e:
            logger.error(f"Analysis and planning failed: {e}")
            state["errors"].append(f"Planning error: {str(e)}")
            state["reasoning"] = "Failed to analyze input"
            state["plan"] = ["Respond with available information"]
        
        return state
    
    def _should_use_tools(self, state: GraphAgentState) -> str:
        """Determine if tools should be used based on the plan."""
        reasoning = state["reasoning"].lower()
        
        # Simple heuristics to determine tool usage
        tool_indicators = [
            "search", "web", "current", "recent", "news", "latest",
            "calculate", "math", "compute", "equation", "number"
        ]
        
        if any(indicator in reasoning for indicator in tool_indicators):
            return "use_tools"
        return "no_tools"
    
    def _execute_tools_node(self, state: GraphAgentState) -> GraphAgentState:
        """Execute tools based on the plan."""
        logger.info("Executing tools")
        
        user_input = state["user_input"]
        reasoning = state["reasoning"]
        
        tool_calls = []
        tool_results = []
        
        try:
            # Determine which tools to use based on reasoning
            if any(word in reasoning.lower() for word in ["search", "web", "current", "recent"]):
                logger.info("Executing web search")
                search_result = self.tool_manager.execute_tool("web_search", query=user_input)
                
                tool_calls.append({
                    "tool": "web_search",
                    "query": user_input,
                    "timestamp": datetime.now().isoformat()
                })
                
                if search_result.success:
                    tool_results.append({
                        "tool": "web_search",
                        "success": True,
                        "result": [r.dict() for r in search_result.result],
                        "summary": f"Found {len(search_result.result)} search results"
                    })
                else:
                    tool_results.append({
                        "tool": "web_search", 
                        "success": False,
                        "error": search_result.error
                    })
            
            if any(word in reasoning.lower() for word in ["calculate", "math", "compute"]):
                # Extract mathematical expression (simplified)
                expression = self._extract_math_expression(user_input)
                if expression:
                    logger.info(f"Executing calculation: {expression}")
                    calc_result = self.tool_manager.execute_tool("calculator", expression=expression)
                    
                    tool_calls.append({
                        "tool": "calculator",
                        "expression": expression,
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    if calc_result.success:
                        tool_results.append({
                            "tool": "calculator",
                            "success": True,
                            "result": calc_result.result,
                            "summary": f"Calculated: {expression} = {calc_result.result}"
                        })
                    else:
                        tool_results.append({
                            "tool": "calculator",
                            "success": False,
                            "error": calc_result.error
                        })
            
            # Update state with tool context
            from .state import update_state_with_tools
            state = update_state_with_tools(state, tool_calls, tool_results)
            
            logger.info(f"Executed {len(tool_calls)} tool calls")
            
        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            state["errors"].append(f"Tool execution error: {str(e)}")
        
        return state
    
    def _generate_response_node(self, state: GraphAgentState) -> GraphAgentState:
        """Generate the final response to the user."""
        logger.info("Generating response")
        
        user_input = state["user_input"]
        memory_summary = state["memory_context"].memory_summary
        tool_results = state["tool_context"].tool_results
        reasoning = state["reasoning"]
        
        # Create response generation prompt
        response_prompt = f"""
        You are Daniel, a helpful and knowledgeable AI agent with access to dynamic memory and tools.
        
        User Request: {user_input}
        
        Memory Context: {memory_summary}
        
        Your Reasoning: {reasoning}
        
        Tool Results: {self._format_tool_results(tool_results)}
        
        Generate a helpful, accurate, and engaging response to the user. 
        Be conversational but informative. If you used tools, integrate the results naturally.
        If you found relevant memories, reference them appropriately.
        Be honest about any limitations or uncertainties.
        """
        
        try:
            messages = [SystemMessage(content=response_prompt)]
            response = self.llm.invoke(messages)
            
            state["response"] = response.content
            state["current_step"] = "complete"
            
            logger.info("Generated response successfully")
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            state["errors"].append(f"Response generation error: {str(e)}")
            state["response"] = "I apologize, but I encountered an error while generating my response. Please try again."
        
        return state
    
    def _store_memory_node(self, state: GraphAgentState) -> GraphAgentState:
        """Store new memories and update the graph."""
        logger.info("Storing new memories")
        
        try:
            # Store episodic memory of this interaction
            interaction_content = f"User: {state['user_input']}\nAssistant: {state['response']}"
            episodic_id = self.memory_manager.add_episodic_memory(
                content=interaction_content,
                context={
                    "session_id": state["session_id"],
                    "turn_count": state["turn_count"],
                    "tools_used": [tc["tool"] for tc in state["tool_context"].recent_tool_calls],
                    "memory_accessed": len(state["memory_context"].relevant_memories)
                }
            )
            
            # Store procedural memory if tools were used
            if state["tool_context"].recent_tool_calls:
                tool_usage_content = f"Successfully used tools for: {state['user_input']}"
                procedural_id = self.memory_manager.add_procedural_memory(
                    content=tool_usage_content,
                    tool_info={
                        "tools_used": state["tool_context"].recent_tool_calls,
                        "results": state["tool_context"].tool_results,
                        "success": len([r for r in state["tool_context"].tool_results if r.get("success", False)])
                    }
                )
                
                # Create relationship between episodic and procedural memory
                self.memory_manager.add_relationship(
                    episodic_id, procedural_id, "USED_TOOLS"
                )
            
            # Store semantic memories from tool results (e.g., search results)
            for result in state["tool_context"].tool_results:
                if result.get("success") and result["tool"] == "web_search":
                    search_results = result.get("result", [])
                    for search_result in search_results[:3]:  # Store top 3 results
                        semantic_content = f"{search_result.get('title', '')}: {search_result.get('snippet', '')}"
                        semantic_id = self.memory_manager.add_semantic_memory(
                            content=semantic_content,
                            properties={
                                "source": "web_search",
                                "url": search_result.get("url", ""),
                                "query": state["user_input"]
                            }
                        )
                        
                        # Link to episodic memory
                        self.memory_manager.add_relationship(
                            episodic_id, semantic_id, "DISCOVERED"
                        )
            
            # Periodic pruning to maintain graph health
            if state["turn_count"] % 10 == 0:  # Prune every 10 interactions
                pruned_count = self.memory_manager.prune_old_memories()
                logger.info(f"Pruned {pruned_count} old memories")
            
            logger.info("Successfully stored new memories")
            
        except Exception as e:
            logger.error(f"Memory storage failed: {e}")
            state["errors"].append(f"Memory storage error: {str(e)}")
        
        return state
    
    def _create_memory_summary(self, memories: List[Dict[str, Any]]) -> str:
        """Create a summary of retrieved memories."""
        if not memories:
            return "No relevant memories found."
        
        summaries = []
        for memory in memories[:5]:  # Summarize top 5 memories
            memory_type = memory.get("type", "unknown")
            content = memory.get("content", "")[:100]  # First 100 chars
            summaries.append(f"{memory_type.title()}: {content}...")
        
        return "\n".join(summaries)
    
    def _extract_plan_steps(self, reasoning: str) -> List[str]:
        """Extract plan steps from reasoning (simplified implementation)."""
        lines = reasoning.split('\n')
        steps = []
        
        for line in lines:
            line = line.strip()
            if any(line.startswith(prefix) for prefix in ['1.', '2.', '3.', '4.', '5.', '-', '*']):
                steps.append(line)
        
        return steps[:5]  # Max 5 steps
    
    def _extract_math_expression(self, text: str) -> Optional[str]:
        """Extract mathematical expression from text (simplified)."""
        import re
        
        # Look for mathematical expressions
        patterns = [
            r'calculate\s+([^.]+)',
            r'what\s+is\s+([0-9+\-*/().\s]+)',
            r'([0-9+\-*/().\s]{3,})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                expression = match.group(1).strip()
                # Basic validation
                if any(op in expression for op in ['+', '-', '*', '/', '(', ')']):
                    return expression
        
        return None
    
    def _format_tool_results(self, tool_results: List[Dict[str, Any]]) -> str:
        """Format tool results for the response prompt."""
        if not tool_results:
            return "No tools were used."
        
        formatted = []
        for result in tool_results:
            if result.get("success"):
                formatted.append(f"✓ {result['tool']}: {result.get('summary', 'Success')}")
            else:
                formatted.append(f"✗ {result['tool']}: {result.get('error', 'Failed')}")
        
        return "\n".join(formatted)
    
    def process_input(self, user_input: str, session_id: str = None) -> str:
        """
        Process user input and return a response.
        
        Args:
            user_input: The user's input message
            session_id: Optional session ID (will generate if not provided)
            
        Returns:
            Agent's response
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        logger.info(f"Processing input for session {session_id}")
        
        # Create initial state
        initial_state = create_initial_state(user_input, session_id)
        
        try:
            # Execute the graph workflow
            final_state = self.graph.invoke(initial_state)
            
            response = final_state.get("response", "I apologize, but I couldn't process your request.")
            
            # Log any errors
            if final_state.get("errors"):
                logger.warning(f"Errors during processing: {final_state['errors']}")
            
            return response
            
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            return f"I apologize, but I encountered an error: {str(e)}"
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent's memory."""
        return self.memory_manager.get_graph_statistics()
    
    def clear_memory(self):
        """Clear all agent memory (use with caution!)."""
        self.memory_manager.clear_all_memories()
        logger.warning("Cleared all agent memory")
    
    def close(self):
        """Close the agent and cleanup resources."""
        self.memory_manager.close()
        logger.info("Daniel Graph Agent closed")
