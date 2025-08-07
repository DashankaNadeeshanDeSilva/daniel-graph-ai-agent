#!/usr/bin/env python3
"""
Setup script for Daniel AI Agent.

This script helps set up the Daniel AI Agent environment,
including dependency installation and configuration validation.
"""

import os
import sys
import subprocess
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).parent

def print_banner():
    """Print setup banner."""
    print("=" * 60)
    print("🤖 Daniel AI Agent Setup")
    print("Graph-based AI with LangGraph & Neo4j")
    print("=" * 60)

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher required")
        print(f"   Current version: {sys.version}")
        return False
    
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True

def install_dependencies():
    """Install Python dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True, cwd=PROJECT_ROOT)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def setup_environment():
    """Set up environment file."""
    print("\n🔧 Setting up environment...")
    
    env_file = PROJECT_ROOT / ".env"
    env_example = PROJECT_ROOT / ".env.example"
    
    if env_file.exists():
        print("⚠️  .env file already exists")
        overwrite = input("   Overwrite? (y/N): ").lower().strip()
        if overwrite != 'y':
            print("   Keeping existing .env file")
            return True
    
    try:
        shutil.copy2(env_example, env_file)
        print("✅ Created .env file from template")
        print("📝 Please edit .env with your API keys and Neo4j settings")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env file: {e}")
        return False

def check_neo4j():
    """Check Neo4j availability."""
    print("\n🔍 Checking Neo4j...")
    
    try:
        import requests
        response = requests.get("http://localhost:7474", timeout=5)
        if response.status_code == 200:
            print("✅ Neo4j is running and accessible")
            return True
    except:
        pass
    
    print("⚠️  Neo4j not detected at localhost:7474")
    print("   Please ensure Neo4j is installed and running")
    print("   Visit: https://neo4j.com/download/")
    return False

def validate_config():
    """Validate configuration."""
    print("\n✅ Configuration validation...")
    
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        print("❌ .env file not found")
        return False
    
    # Check for required variables
    required_vars = [
        "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"
    ]
    
    missing_vars = []
    with open(env_file, 'r') as f:
        content = f.read()
        for var in required_vars:
            if f"{var}=" not in content or f"{var}=your_" in content:
                missing_vars.append(var)
    
    # Check for at least one API key
    has_openai = "OPENAI_API_KEY=" in content and "your_openai" not in content
    has_anthropic = "ANTHROPIC_API_KEY=" in content and "your_anthropic" not in content
    
    if not (has_openai or has_anthropic):
        missing_vars.append("OPENAI_API_KEY or ANTHROPIC_API_KEY")
    
    if missing_vars:
        print("❌ Missing or incomplete configuration:")
        for var in missing_vars:
            print(f"   - {var}")
        print("   Please edit .env file with your actual values")
        return False
    
    print("✅ Configuration looks good")
    return True

def test_installation():
    """Test the installation."""
    print("\n🧪 Testing installation...")
    
    try:
        # Test imports
        sys.path.insert(0, str(PROJECT_ROOT))
        
        from config import config
        from memory import GraphMemoryManager
        from tools import ToolManager
        from agent import DanielGraphAgent
        
        print("✅ All modules imported successfully")
        
        # Test Neo4j connection
        try:
            memory_manager = GraphMemoryManager()
            memory_manager.close()
            print("✅ Neo4j connection successful")
        except Exception as e:
            print(f"⚠️  Neo4j connection failed: {e}")
            print("   Please check your Neo4j configuration")
            return False
        
        print("✅ Installation test passed")
        return True
        
    except Exception as e:
        print(f"❌ Installation test failed: {e}")
        return False

def print_next_steps():
    """Print next steps for the user."""
    print("\n🎉 Setup Complete!")
    print("\n📋 Next Steps:")
    print("1. Edit .env file with your API keys:")
    print(f"   nano {PROJECT_ROOT / '.env'}")
    print("\n2. Ensure Neo4j is running:")
    print("   - Neo4j Desktop: Start your database")
    print("   - Docker: docker run --name daniel-neo4j -p7474:7474 -p7687:7687 -e NEO4J_AUTH=neo4j/password neo4j")
    print("\n3. Run the agent:")
    print("   python main.py --demo          # Demo mode")
    print("   python main.py                # Interactive mode")
    print("   python examples/usage_examples.py  # Examples")
    print("\n4. Visualization:")
    print("   Use '/viz' command in interactive mode")
    print("   Or visit http://localhost:7474 for Neo4j Browser")

def main():
    """Main setup function."""
    print_banner()
    
    # Check requirements
    if not check_python_version():
        return 1
    
    # Install dependencies
    if not install_dependencies():
        return 1
    
    # Setup environment
    if not setup_environment():
        return 1
    
    # Check Neo4j
    check_neo4j()
    
    # Validate configuration
    config_valid = validate_config()
    
    # Test installation
    if config_valid:
        test_installation()
    
    # Print next steps
    print_next_steps()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
