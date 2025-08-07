#!/usr/bin/env python3
"""
Main entry point for Daniel AI Agent.

This script demonstrates how to use the graph-based AI agent with
LangGraph orchestration and Neo4j memory management.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent import DanielGraphAgent
from memory import GraphMemoryManager
from visualization import GraphVisualizer
from utils import setup_logging, create_session_id
from config import config

def main():
    """Main function to run the Daniel AI Agent."""
    
    # Setup logging
    logger = setup_logging(
        log_level=config.logging.log_level,
        log_file=config.logging.log_file
    )
    
    logger.info("Starting Daniel AI Agent")
    
    try:
        # Initialize the agent
        agent = DanielGraphAgent()
        
        # Create a session
        session_id = create_session_id()
        
        print("=" * 60)
        print("🤖 Welcome to Daniel AI Agent!")
        print("A graph-based AI with persistent memory and tool integration")
        print("=" * 60)
        print("Commands:")
        print("  /help    - Show this help message")
        print("  /stats   - Show memory statistics")
        print("  /viz     - Generate graph visualization")
        print("  /clear   - Clear all memories (use with caution!)")
        print("  /quit    - Exit the agent")
        print("=" * 60)
        
        while True:
            try:
                # Get user input
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith('/'):
                    if user_input == '/help':
                        print("\nAvailable commands:")
                        print("  /help    - Show this help message")
                        print("  /stats   - Show memory statistics") 
                        print("  /viz     - Generate graph visualization")
                        print("  /clear   - Clear all memories")
                        print("  /quit    - Exit the agent")
                        continue
                    
                    elif user_input == '/stats':
                        stats = agent.get_memory_stats()
                        print(f"\n📊 Memory Statistics:")
                        print(f"  Total Nodes: {stats['total_nodes']}")
                        print(f"  Total Relationships: {stats['total_relationships']}")
                        print(f"  Average Importance: {stats['avg_importance']:.2f}")
                        print(f"  Memory Types: {stats['type_distribution']}")
                        continue
                    
                    elif user_input == '/viz':
                        print("\n🎨 Generating graph visualization...")
                        visualizer = GraphVisualizer(agent.memory_manager)
                        
                        # Create visualization
                        fig = visualizer.visualize_graph(limit=50, figsize=(12, 8))
                        viz_path = PROJECT_ROOT / "data" / "memory_graph.png"
                        fig.savefig(viz_path, dpi=300, bbox_inches='tight')
                        print(f"   Visualization saved to: {viz_path}")
                        
                        # Generate report
                        report = visualizer.generate_memory_report()
                        report_path = PROJECT_ROOT / "data" / "memory_report.txt"
                        with open(report_path, 'w') as f:
                            f.write(report)
                        print(f"   Report saved to: {report_path}")
                        
                        # Export Neo4j queries
                        queries_path = PROJECT_ROOT / "data" / "neo4j_queries.cypher"
                        visualizer.export_for_neo4j_browser(str(queries_path))
                        print(f"   Neo4j queries saved to: {queries_path}")
                        continue
                    
                    elif user_input == '/clear':
                        confirm = input("⚠️  Are you sure you want to clear ALL memories? (yes/no): ")
                        if confirm.lower() == 'yes':
                            agent.clear_memory()
                            print("🧹 All memories have been cleared.")
                        else:
                            print("Operation cancelled.")
                        continue
                    
                    elif user_input == '/quit':
                        break
                    
                    else:
                        print(f"Unknown command: {user_input}")
                        continue
                
                # Process user input with the agent
                print("\n🤖 Daniel: ", end="")
                response = agent.process_input(user_input, session_id)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error processing input: {e}")
                print(f"\n❌ Error: {e}")
                print("Please try again or use /help for available commands.")
        
        # Cleanup
        agent.close()
        logger.info("Daniel AI Agent shutdown complete")
        
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        print(f"❌ Failed to start Daniel AI Agent: {e}")
        print("\nPlease check:")
        print("1. Neo4j is running and accessible")
        print("2. Environment variables are set correctly (.env file)")
        print("3. Required dependencies are installed")
        return 1
    
    return 0

def demo_mode():
    """Run a demonstration of the agent's capabilities."""
    
    logger = setup_logging(log_level="INFO")
    logger.info("Running Daniel AI Agent demo")
    
    try:
        agent = DanielGraphAgent()
        session_id = create_session_id()
        
        print("🚀 Daniel AI Agent Demo Mode")
        print("=" * 40)
        
        # Demo interactions
        demo_inputs = [
            "Hello! I'm interested in learning about artificial intelligence.",
            "What is machine learning?",
            "Can you search for recent news about AI developments?",
            "Calculate the square root of 144",
            "What did we talk about earlier?",
            "How does graph-based memory work?"
        ]
        
        for i, user_input in enumerate(demo_inputs, 1):
            print(f"\n[Demo {i}/{len(demo_inputs)}]")
            print(f"👤 User: {user_input}")
            
            response = agent.process_input(user_input, session_id)
            print(f"🤖 Daniel: {response}")
            
            # Brief pause for readability
            import time
            time.sleep(2)
        
        # Show final statistics
        print("\n" + "=" * 40)
        print("📊 Final Memory Statistics:")
        stats = agent.get_memory_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        agent.close()
        logger.info("Demo completed successfully")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Daniel AI Agent - Graph-based AI with persistent memory")
    parser.add_argument("--demo", action="store_true", help="Run in demo mode")
    parser.add_argument("--log-level", default="INFO", help="Set logging level")
    
    args = parser.parse_args()
    
    if args.demo:
        demo_mode()
    else:
        sys.exit(main())
