"""
Graph Visualization for Daniel AI Agent.

This module provides capabilities to visualize the Neo4j memory graph
using various tools and techniques.
"""

import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime
import json

from ..memory import GraphMemoryManager
from ..config import config

logger = logging.getLogger(__name__)

class GraphVisualizer:
    """
    Visualizes the Neo4j memory graph using NetworkX and matplotlib.
    Provides various views and analysis of the graph structure.
    """
    
    def __init__(self, memory_manager: GraphMemoryManager = None):
        self.memory_manager = memory_manager or GraphMemoryManager()
    
    def get_graph_data(self, limit: int = 100) -> Dict[str, Any]:
        """
        Retrieve graph data from Neo4j for visualization.
        
        Args:
            limit: Maximum number of nodes to retrieve
            
        Returns:
            Dictionary containing nodes and relationships
        """
        with self.memory_manager.driver.session() as session:
            # Get nodes
            nodes_result = session.run("""
                MATCH (m:Memory)
                RETURN m.id as id, m.type as type, m.content as content, 
                       m.importance as importance, m.access_count as access_count,
                       m.timestamp as timestamp
                ORDER BY m.importance DESC, m.access_count DESC
                LIMIT $limit
            """, {"limit": limit})
            
            nodes = []
            for record in nodes_result:
                nodes.append({
                    "id": record["id"],
                    "type": record["type"],
                    "content": record["content"][:100] if record["content"] else "",  # Truncate for display
                    "importance": record["importance"],
                    "access_count": record["access_count"],
                    "timestamp": record["timestamp"]
                })
            
            # Get relationships
            node_ids = [node["id"] for node in nodes]
            if node_ids:
                relationships_result = session.run("""
                    MATCH (from:Memory)-[r]->(to:Memory)
                    WHERE from.id IN $node_ids AND to.id IN $node_ids
                    RETURN from.id as from_id, to.id as to_id, type(r) as relationship_type,
                           r.strength as strength, r.properties as properties
                """, {"node_ids": node_ids})
                
                relationships = []
                for record in relationships_result:
                    relationships.append({
                        "from": record["from_id"],
                        "to": record["to_id"],
                        "type": record["relationship_type"],
                        "strength": record["strength"] or 1.0,
                        "properties": json.loads(record["properties"] or "{}")
                    })
            else:
                relationships = []
        
        return {
            "nodes": nodes,
            "relationships": relationships,
            "stats": self.memory_manager.get_graph_statistics()
        }
    
    def create_networkx_graph(self, limit: int = 100) -> nx.Graph:
        """
        Create a NetworkX graph from Neo4j data.
        
        Args:
            limit: Maximum number of nodes to include
            
        Returns:
            NetworkX graph object
        """
        graph_data = self.get_graph_data(limit)
        
        # Create NetworkX graph
        G = nx.Graph()
        
        # Add nodes
        for node in graph_data["nodes"]:
            G.add_node(
                node["id"],
                type=node["type"],
                content=node["content"],
                importance=node["importance"],
                access_count=node["access_count"],
                label=f"{node['type']}: {node['content'][:30]}..."
            )
        
        # Add edges
        for rel in graph_data["relationships"]:
            G.add_edge(
                rel["from"],
                rel["to"],
                type=rel["type"],
                strength=rel["strength"],
                label=rel["type"]
            )
        
        logger.info(f"Created NetworkX graph with {len(G.nodes)} nodes and {len(G.edges)} edges")
        return G
    
    def visualize_graph(self, limit: int = 50, figsize: Tuple[int, int] = (15, 10), 
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a visual representation of the memory graph.
        
        Args:
            limit: Maximum number of nodes to visualize
            figsize: Figure size (width, height)
            save_path: Optional path to save the visualization
            
        Returns:
            matplotlib Figure object
        """
        G = self.create_networkx_graph(limit)
        
        if len(G.nodes) == 0:
            logger.warning("No nodes to visualize")
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No memory nodes to display", 
                   ha='center', va='center', transform=ax.transAxes, fontsize=16)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return fig
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Generate layout
        pos = nx.spring_layout(G, k=3, iterations=50, seed=42)
        
        # Define colors for different memory types
        color_map = {
            'semantic': '#FF6B6B',    # Red
            'episodic': '#4ECDC4',    # Teal
            'procedural': '#45B7D1',  # Blue
            'unknown': '#95A5A6'      # Gray
        }
        
        # Get node colors and sizes
        node_colors = [color_map.get(G.nodes[node]['type'], color_map['unknown']) for node in G.nodes()]
        node_sizes = [G.nodes[node]['importance'] * 300 + 100 for node in G.nodes()]
        
        # Draw the graph
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, 
                              alpha=0.8, ax=ax)
        
        # Draw edges with varying thickness based on strength
        edge_widths = [G.edges[edge].get('strength', 1.0) * 2 for edge in G.edges()]
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, ax=ax)
        
        # Add labels for important nodes
        important_nodes = {node: G.nodes[node]['label'][:20] for node in G.nodes() 
                          if G.nodes[node]['importance'] > 1.5}
        if important_nodes:
            nx.draw_networkx_labels(G, pos, important_nodes, font_size=8, ax=ax)
        
        # Create legend
        legend_elements = [plt.scatter([], [], c=color, s=100, label=memory_type.title()) 
                          for memory_type, color in color_map.items() if memory_type != 'unknown']
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98))
        
        # Set title and remove axes
        stats = self.memory_manager.get_graph_statistics()
        ax.set_title(f"Daniel AI Memory Graph\n{stats['total_nodes']} nodes, {stats['total_relationships']} relationships", 
                    fontsize=16, pad=20)
        ax.axis('off')
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Graph visualization saved to {save_path}")
        
        return fig
    
    def analyze_graph_structure(self) -> Dict[str, Any]:
        """
        Analyze the structure and properties of the memory graph.
        
        Returns:
            Dictionary containing various graph metrics
        """
        G = self.create_networkx_graph(limit=1000)  # Analyze larger subset
        
        if len(G.nodes) == 0:
            return {"error": "No nodes available for analysis"}
        
        analysis = {
            "basic_stats": {
                "nodes": len(G.nodes),
                "edges": len(G.edges),
                "density": nx.density(G),
                "is_connected": nx.is_connected(G)
            }
        }
        
        if len(G.nodes) > 1:
            # Centrality measures
            try:
                betweenness = nx.betweenness_centrality(G)
                closeness = nx.closeness_centrality(G)
                degree = nx.degree_centrality(G)
                
                # Find most central nodes
                most_central_nodes = {
                    "betweenness": max(betweenness, key=betweenness.get),
                    "closeness": max(closeness, key=closeness.get),
                    "degree": max(degree, key=degree.get)
                }
                
                analysis["centrality"] = {
                    "most_central_nodes": most_central_nodes,
                    "avg_betweenness": sum(betweenness.values()) / len(betweenness),
                    "avg_closeness": sum(closeness.values()) / len(closeness),
                    "avg_degree": sum(degree.values()) / len(degree)
                }
            except Exception as e:
                logger.warning(f"Centrality analysis failed: {e}")
                analysis["centrality"] = {"error": str(e)}
            
            # Community detection
            try:
                communities = nx.community.greedy_modularity_communities(G)
                analysis["communities"] = {
                    "count": len(communities),
                    "sizes": [len(community) for community in communities],
                    "modularity": nx.community.modularity(G, communities)
                }
            except Exception as e:
                logger.warning(f"Community detection failed: {e}")
                analysis["communities"] = {"error": str(e)}
            
            # Path analysis
            try:
                if nx.is_connected(G):
                    avg_path_length = nx.average_shortest_path_length(G)
                    diameter = nx.diameter(G)
                    analysis["paths"] = {
                        "average_path_length": avg_path_length,
                        "diameter": diameter
                    }
                else:
                    # For disconnected graphs
                    components = list(nx.connected_components(G))
                    largest_component = max(components, key=len)
                    largest_subgraph = G.subgraph(largest_component)
                    
                    analysis["paths"] = {
                        "connected_components": len(components),
                        "largest_component_size": len(largest_component),
                        "largest_component_diameter": nx.diameter(largest_subgraph)
                    }
            except Exception as e:
                logger.warning(f"Path analysis failed: {e}")
                analysis["paths"] = {"error": str(e)}
        
        # Memory type distribution
        type_distribution = {}
        for node in G.nodes():
            node_type = G.nodes[node]['type']
            type_distribution[node_type] = type_distribution.get(node_type, 0) + 1
        
        analysis["memory_types"] = type_distribution
        
        return analysis
    
    def generate_memory_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive text report about the memory graph.
        
        Args:
            save_path: Optional path to save the report
            
        Returns:
            Report content as string
        """
        stats = self.memory_manager.get_graph_statistics()
        analysis = self.analyze_graph_structure()
        
        report_lines = [
            "Daniel AI Memory Graph Report",
            "=" * 40,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "BASIC STATISTICS:",
            f"  Total Memory Nodes: {stats['total_nodes']}",
            f"  Total Relationships: {stats['total_relationships']}",
            f"  Average Importance: {stats['avg_importance']:.2f}",
            f"  Max Access Count: {stats['max_access_count']}",
            "",
            "MEMORY TYPE DISTRIBUTION:",
        ]
        
        for memory_type, count in stats['type_distribution'].items():
            percentage = (count / stats['total_nodes'] * 100) if stats['total_nodes'] > 0 else 0
            report_lines.append(f"  {memory_type.title()}: {count} ({percentage:.1f}%)")
        
        if "basic_stats" in analysis:
            report_lines.extend([
                "",
                "GRAPH STRUCTURE ANALYSIS:",
                f"  Graph Density: {analysis['basic_stats']['density']:.3f}",
                f"  Is Connected: {analysis['basic_stats']['is_connected']}",
            ])
            
            if "centrality" in analysis and "error" not in analysis["centrality"]:
                report_lines.extend([
                    "",
                    "CENTRALITY ANALYSIS:",
                    f"  Average Betweenness Centrality: {analysis['centrality']['avg_betweenness']:.3f}",
                    f"  Average Closeness Centrality: {analysis['centrality']['avg_closeness']:.3f}",
                    f"  Average Degree Centrality: {analysis['centrality']['avg_degree']:.3f}",
                ])
            
            if "communities" in analysis and "error" not in analysis["communities"]:
                report_lines.extend([
                    "",
                    "COMMUNITY STRUCTURE:",
                    f"  Number of Communities: {analysis['communities']['count']}",
                    f"  Community Sizes: {analysis['communities']['sizes']}",
                    f"  Modularity Score: {analysis['communities']['modularity']:.3f}",
                ])
            
            if "paths" in analysis and "error" not in analysis["paths"]:
                report_lines.append("")
                report_lines.append("PATH ANALYSIS:")
                if "average_path_length" in analysis["paths"]:
                    report_lines.extend([
                        f"  Average Path Length: {analysis['paths']['average_path_length']:.2f}",
                        f"  Graph Diameter: {analysis['paths']['diameter']}",
                    ])
                elif "connected_components" in analysis["paths"]:
                    report_lines.extend([
                        f"  Connected Components: {analysis['paths']['connected_components']}",
                        f"  Largest Component Size: {analysis['paths']['largest_component_size']}",
                        f"  Largest Component Diameter: {analysis['paths']['largest_component_diameter']}",
                    ])
        
        report_lines.extend([
            "",
            "RECOMMENDATIONS:",
            "- Consider pruning low-importance, rarely accessed memories",
            "- Monitor graph density to maintain performance",
            "- Balance different types of memories for optimal knowledge representation",
            ""
        ])
        
        report_content = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info(f"Memory report saved to {save_path}")
        
        return report_content
    
    def export_for_neo4j_browser(self, output_path: str):
        """
        Export graph data in a format suitable for Neo4j Browser visualization.
        
        Args:
            output_path: Path to save the Cypher queries
        """
        cypher_queries = [
            "// Cypher queries to recreate the memory graph in Neo4j Browser",
            "// Run these queries in Neo4j Browser to visualize the graph",
            "",
            "// Clear existing data (optional)",
            "// MATCH (n:Memory) DETACH DELETE n;",
            "",
            "// Sample visualization queries:",
            "",
            "// 1. View all memories colored by type",
            "MATCH (m:Memory) RETURN m LIMIT 50;",
            "",
            "// 2. View memories and their relationships",
            "MATCH (m:Memory)-[r]-(n:Memory) RETURN m, r, n LIMIT 25;",
            "",
            "// 3. View high-importance memories",
            "MATCH (m:Memory) WHERE m.importance > 1.5 RETURN m;",
            "",
            "// 4. View recent memories",
            "MATCH (m:Memory) WHERE m.timestamp > datetime().epochMillis - duration({days: 7}).milliseconds RETURN m;",
            "",
            "// 5. View memory paths",
            "MATCH p=(start:Memory)-[*1..3]-(end:Memory) WHERE start.importance > 2.0 RETURN p LIMIT 10;",
        ]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(cypher_queries))
        
        logger.info(f"Neo4j Browser queries exported to {output_path}")

def create_visualization_dashboard():
    """
    Create a comprehensive visualization dashboard (placeholder for future implementation).
    This could be extended to create an interactive web dashboard using tools like Streamlit or Dash.
    """
    # This would create an interactive dashboard
    # For now, it's a placeholder for future development
    logger.info("Interactive dashboard creation not yet implemented")
    logger.info("Use visualize_graph() method for static visualizations")
