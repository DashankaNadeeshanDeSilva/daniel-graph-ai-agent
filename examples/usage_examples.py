"""
Example usage of Daniel AI Agent components.

This script demonstrates how to use individual components
of the Daniel AI Agent system.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent import DanielGraphAgent
from memory import GraphMemoryManager  
from tools import ToolManager
from visualization import GraphVisualizer
from utils import setup_logging, create_session_id

def example_memory_operations():
    """Demonstrate memory operations."""
    print("🧠 Memory Operations Example")
    print("=" * 40)
    
    # Initialize memory manager
    memory_manager = GraphMemoryManager()
    
    # Add different types of memories
    semantic_id = memory_manager.add_semantic_memory(
        content="Python is a high-level programming language",
        properties={"domain": "programming", "language": "English"}
    )
    print(f"✅ Added semantic memory: {semantic_id}")
    
    episodic_id = memory_manager.add_episodic_memory(
        content="User asked about Python programming at 2024-01-15 10:30 AM",
        context={"timestamp": "2024-01-15T10:30:00", "topic": "programming"}
    )
    print(f"✅ Added episodic memory: {episodic_id}")
    
    procedural_id = memory_manager.add_procedural_memory(
        content="Successfully used web search to find Python documentation",
        tool_info={"tool": "web_search", "query": "Python documentation", "success": True}
    )
    print(f"✅ Added procedural memory: {procedural_id}")
    
    # Add relationships
    memory_manager.add_relationship(semantic_id, episodic_id, "RELATES_TO")
    memory_manager.add_relationship(episodic_id, procedural_id, "USED_TOOLS")
    print("✅ Added relationships between memories")
    
    # Retrieve related memories
    related = memory_manager.retrieve_related_memories("Python programming")
    print(f"🔍 Found {len(related)} related memories for 'Python programming'")
    
    # Get statistics
    stats = memory_manager.get_graph_statistics()
    print(f"📊 Graph has {stats['total_nodes']} nodes and {stats['total_relationships']} relationships")
    
    memory_manager.close()

def example_tool_usage():
    """Demonstrate tool usage."""
    print("\n🔧 Tool Usage Example")
    print("=" * 40)
    
    tool_manager = ToolManager()
    
    # Web search
    print("🌐 Performing web search...")
    search_result = tool_manager.execute_tool(
        "web_search", 
        query="latest developments in artificial intelligence", 
        max_results=3
    )
    
    if search_result.success:
        print(f"✅ Search successful: {len(search_result.result)} results found")
        for i, result in enumerate(search_result.result[:2], 1):
            print(f"   {i}. {result.title[:50]}...")
    else:
        print(f"❌ Search failed: {search_result.error}")
    
    # Calculator
    print("\n🧮 Performing calculation...")
    calc_result = tool_manager.execute_tool("calculator", expression="(15 * 8) + (100 / 4)")
    
    if calc_result.success:
        print(f"✅ Calculation successful: {calc_result.result}")
    else:
        print(f"❌ Calculation failed: {calc_result.error}")
    
    # Tool history
    history = tool_manager.get_tool_usage_history()
    print(f"📈 Tool usage history: {len(history)} entries")

def example_agent_workflow():
    """Demonstrate the full agent workflow."""
    print("\n🤖 Agent Workflow Example")
    print("=" * 40)
    
    agent = DanielGraphAgent()
    session_id = create_session_id()
    
    # Example interactions
    interactions = [
        "Hello! Tell me about machine learning.",
        "What's the difference between supervised and unsupervised learning?",
        "Can you search for recent AI breakthroughs?",
        "Calculate 2^10",
        "What did we discuss about machine learning?"
    ]
    
    for i, user_input in enumerate(interactions, 1):
        print(f"\n[Interaction {i}] User: {user_input}")
        response = agent.process_input(user_input, session_id)
        print(f"Daniel: {response[:100]}..." if len(response) > 100 else f"Daniel: {response}")
    
    # Show final statistics
    stats = agent.get_memory_stats()
    print(f"\n📊 Final stats: {stats['total_nodes']} memories, {stats['total_relationships']} relationships")
    
    agent.close()

def example_visualization():
    """Demonstrate graph visualization."""
    print("\n🎨 Visualization Example")
    print("=" * 40)
    
    # Create some sample data first
    memory_manager = GraphMemoryManager()
    
    # Add sample memories
    memories = [
        ("AI is a branch of computer science", "semantic"),
        ("Machine learning is a subset of AI", "semantic"), 
        ("User asked about AI on Monday", "episodic"),
        ("Successfully searched for AI papers", "procedural")
    ]
    
    memory_ids = []
    for content, mem_type in memories:
        if mem_type == "semantic":
            mem_id = memory_manager.add_semantic_memory(content)
        elif mem_type == "episodic":
            mem_id = memory_manager.add_episodic_memory(content)
        else:
            mem_id = memory_manager.add_procedural_memory(content)
        memory_ids.append(mem_id)
    
    # Add relationships
    memory_manager.add_relationship(memory_ids[0], memory_ids[1], "CONTAINS")
    memory_manager.add_relationship(memory_ids[2], memory_ids[0], "ASKED_ABOUT")
    memory_manager.add_relationship(memory_ids[2], memory_ids[3], "USED_TOOLS")
    
    # Create visualizer
    visualizer = GraphVisualizer(memory_manager)
    
    # Generate visualization
    print("📊 Creating graph visualization...")
    fig = visualizer.visualize_graph(limit=20, figsize=(10, 8))
    
    # Save visualization
    viz_path = PROJECT_ROOT / "examples" / "sample_graph.png"
    fig.savefig(viz_path, dpi=300, bbox_inches='tight')
    print(f"✅ Visualization saved to: {viz_path}")
    
    # Generate analysis report
    analysis = visualizer.analyze_graph_structure()
    print(f"🔍 Graph analysis: {analysis['basic_stats']}")
    
    # Generate text report
    report = visualizer.generate_memory_report()
    report_path = PROJECT_ROOT / "examples" / "sample_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"📄 Report saved to: {report_path}")
    
    memory_manager.close()

def main():
    """Run all examples."""
    print("🚀 Daniel AI Agent Examples")
    print("=" * 60)
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    try:
        # Run examples
        example_memory_operations()
        example_tool_usage()
        example_agent_workflow()
        example_visualization()
        
        print("\n✅ All examples completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python main.py' for interactive mode")
        print("2. Run 'python main.py --demo' for a demo")
        print("3. Check the generated files in the examples/ directory")
        
    except Exception as e:
        print(f"\n❌ Example failed: {e}")
        print("Please check your configuration and ensure Neo4j is running.")

if __name__ == "__main__":
    main()
