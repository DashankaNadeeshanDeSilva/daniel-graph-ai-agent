"""
Graph-Based AI Agent with LangGraph and Neo4j
==============================================

This project implements a sophisticated AI agent that combines:
- LangGraph for orchestration and short-term reasoning
- Neo4j for dynamic long-term graph memory (semantic, episodic, procedural)
- DuckDuckGo search for external tool integration
- Dynamic graph pruning and visualization capabilities

Architecture:
- memory/: Graph memory management and Neo4j operations
- agent/: LangGraph-based agent workflow and state management  
- tools/: External tool integrations (search, etc.)
- visualization/: Graph visualization and analysis
- utils/: Configuration and utility functions
"""

import os
from pathlib import Path

# Project structure
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

__version__ = "1.0.0"
__author__ = "Daniel AI Agent"
