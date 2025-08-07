"""
Configuration management for the Daniel AI Agent.

This module handles loading and validating configuration from environment variables
and provides centralized access to all configuration parameters.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import BaseSettings, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Neo4jConfig(BaseSettings):
    """Neo4j database configuration."""
    uri: str = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    username: str = Field(default="neo4j", env="NEO4J_USERNAME")
    password: str = Field(default="password", env="NEO4J_PASSWORD")
    database: str = Field(default="neo4j", env="NEO4J_DATABASE")

class LLMConfig(BaseSettings):
    """Language model configuration."""
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    default_model: str = Field(default="openai:gpt-4o", env="DEFAULT_MODEL")
    temperature: float = Field(default=0.7, env="TEMPERATURE")
    max_tokens: int = Field(default=4000, env="MAX_TOKENS")

class MemoryConfig(BaseSettings):
    """Memory and graph configuration."""
    max_memory_nodes: int = Field(default=10000, env="MAX_MEMORY_NODES")
    memory_retention_days: int = Field(default=30, env="MEMORY_RETENTION_DAYS")
    pruning_threshold: float = Field(default=0.3, env="PRUNING_THRESHOLD")
    
class LoggingConfig(BaseSettings):
    """Logging configuration."""
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="logs/daniel_agent.log", env="LOG_FILE")

class Config:
    """Main configuration class that aggregates all config sections."""
    
    def __init__(self):
        self.neo4j = Neo4jConfig()
        self.llm = LLMConfig()
        self.memory = MemoryConfig()
        self.logging = LoggingConfig()
        
        # Validate essential configurations
        self._validate_config()
    
    def _validate_config(self):
        """Validate that essential configuration is present."""
        if not (self.llm.openai_api_key or self.llm.anthropic_api_key):
            raise ValueError("At least one LLM API key (OpenAI or Anthropic) must be provided")
        
        if not self.neo4j.password or self.neo4j.password == "password":
            print("Warning: Using default Neo4j password. Please set NEO4J_PASSWORD environment variable.")
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get configuration for the selected language model."""
        if self.llm.default_model.startswith("openai:"):
            if not self.llm.openai_api_key:
                raise ValueError("OpenAI API key required for OpenAI models")
            return {
                "model": self.llm.default_model.replace("openai:", ""),
                "api_key": self.llm.openai_api_key,
                "temperature": self.llm.temperature,
                "max_tokens": self.llm.max_tokens
            }
        elif self.llm.default_model.startswith("anthropic:"):
            if not self.llm.anthropic_api_key:
                raise ValueError("Anthropic API key required for Anthropic models")
            return {
                "model": self.llm.default_model.replace("anthropic:", ""),
                "api_key": self.llm.anthropic_api_key,
                "temperature": self.llm.temperature,
                "max_tokens": self.llm.max_tokens
            }
        else:
            raise ValueError(f"Unsupported model: {self.llm.default_model}")

# Global configuration instance
config = Config()
