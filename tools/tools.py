"""
Tool integration for Daniel AI Agent.

This module provides integration with external tools like web search,
APIs, and other services that the agent can use to gather information
and perform actions.
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None

from pydantic import BaseModel

logger = logging.getLogger(__name__)

class ToolResult(BaseModel):
    """Result from a tool execution."""
    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: datetime

class SearchResult(BaseModel):
    """Result from a search operation."""
    title: str
    url: str
    snippet: str
    relevance_score: float = 1.0

class WebSearchTool:
    """
    Web search tool using DuckDuckGo.
    Provides search capabilities while respecting privacy.
    """
    
    def __init__(self):
        if DDGS is None:
            logger.warning("DuckDuckGo search not available. Install with: pip install duckduckgo-search")
            self.available = False
        else:
            self.available = True
    
    def search(self, query: str, max_results: int = 5) -> ToolResult:
        """
        Perform web search using DuckDuckGo.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            
        Returns:
            ToolResult containing search results
        """
        start_time = datetime.now()
        
        if not self.available:
            return ToolResult(
                tool_name="web_search",
                success=False,
                result=None,
                error="DuckDuckGo search not available",
                timestamp=start_time
            )
        
        try:
            with DDGS() as ddgs:
                results = []
                for result in ddgs.text(query, max_results=max_results):
                    search_result = SearchResult(
                        title=result.get("title", ""),
                        url=result.get("href", ""),
                        snippet=result.get("body", "")
                    )
                    results.append(search_result)
                
                execution_time = (datetime.now() - start_time).total_seconds()
                
                logger.info(f"Web search for '{query}' returned {len(results)} results")
                
                return ToolResult(
                    tool_name="web_search",
                    success=True,
                    result=results,
                    execution_time=execution_time,
                    timestamp=start_time
                )
                
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            logger.error(f"Web search failed: {e}")
            
            return ToolResult(
                tool_name="web_search",
                success=False,
                result=None,
                error=str(e),
                execution_time=execution_time,
                timestamp=start_time
            )

class CalculatorTool:
    """
    Simple calculator tool for basic mathematical operations.
    Demonstrates how to add additional tools to the agent.
    """
    
    def calculate(self, expression: str) -> ToolResult:
        """
        Evaluate a mathematical expression safely.
        
        Args:
            expression: Mathematical expression to evaluate
            
        Returns:
            ToolResult containing the calculation result
        """
        start_time = datetime.now()
        
        try:
            # Simple safety check - only allow basic math operations
            allowed_chars = set('0123456789+-*/().,eE ')
            if not all(c in allowed_chars for c in expression):
                raise ValueError("Expression contains invalid characters")
            
            # Use eval safely for basic math (in production, use a proper math parser)
            result = eval(expression, {"__builtins__": {}}, {})
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(f"Calculator: {expression} = {result}")
            
            return ToolResult(
                tool_name="calculator",
                success=True,
                result=result,
                execution_time=execution_time,
                timestamp=start_time
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            logger.error(f"Calculator error: {e}")
            
            return ToolResult(
                tool_name="calculator",
                success=False,
                result=None,
                error=str(e),
                execution_time=execution_time,
                timestamp=start_time
            )

class ToolManager:
    """
    Manages all available tools and provides a unified interface
    for the agent to interact with them.
    """
    
    def __init__(self):
        self.tools = {
            "web_search": WebSearchTool(),
            "calculator": CalculatorTool()
        }
        self.tool_usage_history = []
    
    def get_available_tools(self) -> List[str]:
        """Get list of available tool names."""
        return list(self.tools.keys())
    
    def get_tool_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all available tools."""
        return {
            "web_search": {
                "description": "Search the web using DuckDuckGo",
                "parameters": {
                    "query": "Search query string",
                    "max_results": "Maximum number of results (default: 5)"
                },
                "available": self.tools["web_search"].available
            },
            "calculator": {
                "description": "Perform basic mathematical calculations",
                "parameters": {
                    "expression": "Mathematical expression to evaluate"
                },
                "available": True
            }
        }
    
    def execute_tool(self, tool_name: str, **kwargs) -> ToolResult:
        """
        Execute a tool with given parameters.
        
        Args:
            tool_name: Name of the tool to execute
            **kwargs: Tool-specific parameters
            
        Returns:
            ToolResult containing execution result
        """
        if tool_name not in self.tools:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                result=None,
                error=f"Tool '{tool_name}' not found",
                timestamp=datetime.now()
            )
        
        tool = self.tools[tool_name]
        
        try:
            if tool_name == "web_search":
                result = tool.search(**kwargs)
            elif tool_name == "calculator":
                result = tool.calculate(**kwargs)
            else:
                result = ToolResult(
                    tool_name=tool_name,
                    success=False,
                    result=None,
                    error=f"Tool execution not implemented for '{tool_name}'",
                    timestamp=datetime.now()
                )
            
            # Record tool usage for procedural memory
            self.tool_usage_history.append({
                "tool_name": tool_name,
                "parameters": kwargs,
                "result": result,
                "timestamp": datetime.now().isoformat()
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            return ToolResult(
                tool_name=tool_name,
                success=False,
                result=None,
                error=str(e),
                timestamp=datetime.now()
            )
    
    def get_tool_usage_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent tool usage history for procedural memory."""
        return self.tool_usage_history[-limit:]
    
    def clear_history(self):
        """Clear tool usage history."""
        self.tool_usage_history.clear()
        logger.info("Cleared tool usage history")

# LangChain-compatible tool functions for LangGraph integration
def web_search_tool(query: str, max_results: int = 5) -> str:
    """
    LangChain-compatible web search tool function.
    
    Args:
        query: Search query
        max_results: Maximum number of results
        
    Returns:
        Formatted search results as string
    """
    tool_manager = ToolManager()
    result = tool_manager.execute_tool("web_search", query=query, max_results=max_results)
    
    if result.success:
        search_results = result.result
        formatted_results = []
        
        for i, search_result in enumerate(search_results, 1):
            formatted_results.append(f"{i}. {search_result.title}\n   {search_result.snippet}\n   URL: {search_result.url}")
        
        return f"Search results for '{query}':\n\n" + "\n\n".join(formatted_results)
    else:
        return f"Search failed: {result.error}"

def calculator_tool(expression: str) -> str:
    """
    LangChain-compatible calculator tool function.
    
    Args:
        expression: Mathematical expression to calculate
        
    Returns:
        Calculation result as string
    """
    tool_manager = ToolManager()
    result = tool_manager.execute_tool("calculator", expression=expression)
    
    if result.success:
        return f"Calculation: {expression} = {result.result}"
    else:
        return f"Calculation failed: {result.error}"
