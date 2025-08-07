"""
Graph Memory Management for Daniel AI Agent.

This module provides the core memory management functionality using Neo4j
as a dynamic graph database for storing semantic, episodic, and procedural memory.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import logging
from neo4j import GraphDatabase, Driver
from pydantic import BaseModel
import json
import uuid

from ..config import config

logger = logging.getLogger(__name__)

class MemoryNode(BaseModel):
    """Represents a memory node in the graph."""
    id: str
    type: str  # semantic, episodic, procedural
    content: str
    timestamp: datetime
    properties: Dict[str, Any] = {}
    importance: float = 1.0
    access_count: int = 0

class MemoryRelationship(BaseModel):
    """Represents a relationship between memory nodes."""
    from_node: str
    to_node: str
    relationship_type: str
    properties: Dict[str, Any] = {}
    strength: float = 1.0

class GraphMemoryManager:
    """
    Manages the Neo4j graph database for dynamic memory storage.
    
    Handles three types of memory:
    - Semantic: Facts and general knowledge
    - Episodic: Specific experiences and events
    - Procedural: Process patterns and tool usage
    """
    
    def __init__(self):
        self.driver: Optional[Driver] = None
        self.connect()
        self._ensure_constraints()
    
    def connect(self):
        """Establish connection to Neo4j database."""
        try:
            self.driver = GraphDatabase.driver(
                config.neo4j.uri,
                auth=(config.neo4j.username, config.neo4j.password)
            )
            # Test connection
            self.driver.verify_connectivity()
            logger.info("Connected to Neo4j database")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
    
    def _ensure_constraints(self):
        """Create necessary constraints and indexes."""
        with self.driver.session() as session:
            # Create unique constraints
            session.run("CREATE CONSTRAINT memory_id_unique IF NOT EXISTS FOR (m:Memory) REQUIRE m.id IS UNIQUE")
            
            # Create indexes for performance
            session.run("CREATE INDEX memory_type_idx IF NOT EXISTS FOR (m:Memory) ON (m.type)")
            session.run("CREATE INDEX memory_timestamp_idx IF NOT EXISTS FOR (m:Memory) ON (m.timestamp)")
            session.run("CREATE INDEX memory_importance_idx IF NOT EXISTS FOR (m:Memory) ON (m.importance)")
    
    def add_semantic_memory(self, content: str, properties: Dict[str, Any] = None) -> str:
        """
        Add semantic memory (facts, general knowledge).
        
        Args:
            content: The factual content to store
            properties: Additional properties for the memory node
            
        Returns:
            Memory node ID
        """
        return self._add_memory_node("semantic", content, properties or {})
    
    def add_episodic_memory(self, content: str, context: Dict[str, Any] = None) -> str:
        """
        Add episodic memory (experiences, events).
        
        Args:
            content: The experience or event to store
            context: Contextual information (location, participants, etc.)
            
        Returns:
            Memory node ID
        """
        properties = {"context": context or {}}
        return self._add_memory_node("episodic", content, properties)
    
    def add_procedural_memory(self, content: str, tool_info: Dict[str, Any] = None) -> str:
        """
        Add procedural memory (processes, tool usage patterns).
        
        Args:
            content: The procedural knowledge to store
            tool_info: Information about tools used, outcomes, etc.
            
        Returns:
            Memory node ID
        """
        properties = {"tool_info": tool_info or {}}
        return self._add_memory_node("procedural", content, properties)
    
    def _add_memory_node(self, memory_type: str, content: str, properties: Dict[str, Any]) -> str:
        """Internal method to add a memory node to the graph."""
        memory_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        with self.driver.session() as session:
            # Check for similar existing memories
            similar_memories = self._find_similar_memories(session, content, memory_type)
            
            if similar_memories:
                # Update existing memory instead of creating duplicate
                return self._update_existing_memory(session, similar_memories[0], content, properties)
            
            # Create new memory node
            session.run("""
                CREATE (m:Memory {
                    id: $id,
                    type: $type,
                    content: $content,
                    timestamp: $timestamp,
                    properties: $properties,
                    importance: $importance,
                    access_count: $access_count
                })
            """, {
                "id": memory_id,
                "type": memory_type,
                "content": content,
                "timestamp": timestamp,
                "properties": json.dumps(properties),
                "importance": 1.0,
                "access_count": 0
            })
            
            logger.info(f"Added {memory_type} memory: {memory_id}")
            return memory_id
    
    def _find_similar_memories(self, session, content: str, memory_type: str, threshold: float = 0.8) -> List[Dict]:
        """Find similar memories to avoid duplication."""
        # Simple content similarity - in production, use vector embeddings
        result = session.run("""
            MATCH (m:Memory {type: $type})
            WHERE m.content CONTAINS $content_snippet
            RETURN m.id as id, m.content as content, m.importance as importance
            LIMIT 5
        """, {
            "type": memory_type,
            "content_snippet": content[:50]  # Simple similarity check
        })
        
        return [record.data() for record in result]
    
    def _update_existing_memory(self, session, existing_memory: Dict, new_content: str, properties: Dict[str, Any]) -> str:
        """Update an existing memory with new information."""
        memory_id = existing_memory["id"]
        
        # Increment importance and access count
        session.run("""
            MATCH (m:Memory {id: $id})
            SET m.content = $content,
                m.timestamp = $timestamp,
                m.properties = $properties,
                m.importance = m.importance + 0.1,
                m.access_count = m.access_count + 1
        """, {
            "id": memory_id,
            "content": new_content,
            "timestamp": datetime.now().isoformat(),
            "properties": json.dumps(properties)
        })
        
        logger.info(f"Updated existing memory: {memory_id}")
        return memory_id
    
    def add_relationship(self, from_memory_id: str, to_memory_id: str, 
                        relationship_type: str, properties: Dict[str, Any] = None) -> bool:
        """
        Add a relationship between two memory nodes.
        
        Args:
            from_memory_id: Source memory node ID
            to_memory_id: Target memory node ID
            relationship_type: Type of relationship (RELATES_TO, CAUSED_BY, etc.)
            properties: Additional relationship properties
            
        Returns:
            True if relationship was created successfully
        """
        with self.driver.session() as session:
            try:
                session.run("""
                    MATCH (from:Memory {id: $from_id}), (to:Memory {id: $to_id})
                    MERGE (from)-[r:%s]->(to)
                    SET r.properties = $properties,
                        r.strength = COALESCE(r.strength + 0.1, 1.0),
                        r.created = $timestamp
                """ % relationship_type, {
                    "from_id": from_memory_id,
                    "to_id": to_memory_id,
                    "properties": json.dumps(properties or {}),
                    "timestamp": datetime.now().isoformat()
                })
                
                logger.info(f"Added relationship {relationship_type} between {from_memory_id} and {to_memory_id}")
                return True
            except Exception as e:
                logger.error(f"Failed to add relationship: {e}")
                return False
    
    def retrieve_related_memories(self, query: str, memory_type: Optional[str] = None, limit: int = 10) -> List[Dict]:
        """
        Retrieve memories related to a query.
        
        Args:
            query: Search query
            memory_type: Optional filter by memory type
            limit: Maximum number of memories to return
            
        Returns:
            List of related memory nodes with their relationships
        """
        with self.driver.session() as session:
            type_filter = f"AND m.type = '{memory_type}'" if memory_type else ""
            
            result = session.run(f"""
                MATCH (m:Memory)
                WHERE m.content CONTAINS $query {type_filter}
                OPTIONAL MATCH (m)-[r]-(related:Memory)
                RETURN m.id as id, m.type as type, m.content as content, 
                       m.importance as importance, m.access_count as access_count,
                       collect({{
                           related_id: related.id,
                           related_content: related.content,
                           relationship: type(r),
                           strength: r.strength
                       }}) as relationships
                ORDER BY m.importance DESC, m.access_count DESC
                LIMIT $limit
            """, {
                "query": query,
                "limit": limit
            })
            
            memories = []
            for record in result:
                # Update access count
                session.run("MATCH (m:Memory {id: $id}) SET m.access_count = m.access_count + 1", 
                          {"id": record["id"]})
                
                memories.append({
                    "id": record["id"],
                    "type": record["type"],
                    "content": record["content"],
                    "importance": record["importance"],
                    "access_count": record["access_count"],
                    "relationships": [r for r in record["relationships"] if r["related_id"]]
                })
            
            return memories
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current graph state."""
        with self.driver.session() as session:
            stats = session.run("""
                MATCH (m:Memory)
                OPTIONAL MATCH ()-[r]-()
                RETURN 
                    count(DISTINCT m) as total_nodes,
                    count(DISTINCT r) as total_relationships,
                    collect(DISTINCT m.type) as memory_types,
                    avg(m.importance) as avg_importance,
                    max(m.access_count) as max_access_count
            """).single()
            
            type_counts = {}
            for memory_type in ["semantic", "episodic", "procedural"]:
                count_result = session.run(
                    "MATCH (m:Memory {type: $type}) RETURN count(m) as count",
                    {"type": memory_type}
                ).single()
                type_counts[memory_type] = count_result["count"]
            
            return {
                "total_nodes": stats["total_nodes"],
                "total_relationships": stats["total_relationships"],
                "memory_types": stats["memory_types"],
                "avg_importance": float(stats["avg_importance"]) if stats["avg_importance"] else 0,
                "max_access_count": stats["max_access_count"],
                "type_distribution": type_counts
            }
    
    def prune_old_memories(self) -> int:
        """
        Prune old and low-importance memories to maintain graph performance.
        
        Returns:
            Number of memories pruned
        """
        cutoff_date = (datetime.now() - timedelta(days=config.memory.memory_retention_days)).isoformat()
        
        with self.driver.session() as session:
            # Remove low importance, old memories that haven't been accessed recently
            result = session.run("""
                MATCH (m:Memory)
                WHERE m.timestamp < $cutoff_date 
                  AND m.importance < $threshold
                  AND m.access_count < 2
                DETACH DELETE m
                RETURN count(m) as deleted_count
            """, {
                "cutoff_date": cutoff_date,
                "threshold": config.memory.pruning_threshold
            })
            
            deleted_count = result.single()["deleted_count"]
            logger.info(f"Pruned {deleted_count} old memories")
            return deleted_count
    
    def clear_all_memories(self):
        """Clear all memories (use with caution!)."""
        with self.driver.session() as session:
            session.run("MATCH (n:Memory) DETACH DELETE n")
            logger.warning("Cleared all memories from graph")
