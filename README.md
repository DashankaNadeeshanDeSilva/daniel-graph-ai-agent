# Daniel AI Agent v1.0

A sophisticated graph-based AI agent built with **LangGraph** and **Neo4j** that features dynamic long-term memory, tool integration, and advanced reasoning capabilities.

## 🚀 Features

### Core Capabilities
- **LangGraph Orchestration**: Advanced workflow management with state persistence
- **Neo4j Graph Memory**: Dynamic long-term memory with three types:
  - **Semantic Memory**: Facts and general knowledge
  - **Episodic Memory**: Specific experiences and interactions
  - **Procedural Memory**: Tool usage patterns and procedures
- **Tool Integration**: Web search (DuckDuckGo) and calculator tools
- **Memory Evolution**: Dynamic graph updates, pruning, and optimization
- **Visualization**: Comprehensive graph visualization and analysis

### Advanced Features
- **Memory Retrieval**: Context-aware memory search and relevance scoring
- **Graph Pruning**: Automatic cleanup of old/irrelevant memories
- **Relationship Learning**: Dynamic relationship creation between memories
- **Tool Learning**: Learns from tool usage patterns for future optimization
- **Error Handling**: Robust error handling with retry mechanisms

## 📋 Prerequisites

### System Requirements
- Python 3.8+
- Neo4j Database (v5.0+)
- At least 4GB RAM recommended

### API Keys Required
Choose one or both:
- **OpenAI API Key** (for GPT-4 models)
- **Anthropic API Key** (for Claude models)

## 🛠️ Installation

### 1. Clone or Download the Project
```bash
# The project is already in your directory:
# /Users/dashankadesilva/Drive/Projects/Project Daniel/Daniel v1.0
cd "/Users/dashankadesilva/Drive/Projects/Project Daniel/Daniel v1.0"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up Neo4j Database

#### Option A: Neo4j Desktop (Recommended)
1. Download [Neo4j Desktop](https://neo4j.com/download/)
2. Create a new database
3. Set password (remember this for configuration)
4. Start the database

#### Option B: Neo4j Docker
```bash
docker run \
    --name daniel-neo4j \
    -p7474:7474 -p7687:7687 \
    -d \
    -v daniel-neo4j-data:/data \
    -v daniel-neo4j-logs:/logs \
    -e NEO4J_AUTH=neo4j/your_password \
    neo4j:latest
```

### 4. Configure Environment Variables
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your actual values
nano .env
```

Required configuration in `.env`:
```bash
# Neo4j Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# LLM Configuration (choose one)
OPENAI_API_KEY=your_openai_api_key
# OR
ANTHROPIC_API_KEY=your_anthropic_api_key

# Model Selection
DEFAULT_MODEL=openai:gpt-4o
# OR
DEFAULT_MODEL=anthropic:claude-3-5-sonnet-20241022
```

## 🚀 Usage

### Interactive Mode
```bash
python main.py
```

This starts an interactive session where you can:
- Chat with the agent
- Use commands like `/stats`, `/viz`, `/help`
- See the agent learn and build memories over time

### Demo Mode
```bash
python main.py --demo
```

Runs a demonstration showing the agent's capabilities.

### Available Commands in Interactive Mode
- `/help` - Show available commands
- `/stats` - Display memory statistics
- `/viz` - Generate graph visualization
- `/clear` - Clear all memories (use with caution!)
- `/quit` - Exit the agent

## 🧠 How It Works

### 1. Agent Workflow (LangGraph)
```
User Input → Memory Retrieval → Analysis & Planning → Tool Execution → Response Generation → Memory Storage
```

### 2. Memory Types
- **Semantic**: `"Paris is the capital of France"`
- **Episodic**: `"User asked about Paris on 2024-01-15"`
- **Procedural**: `"Successfully used web search for geography questions"`

### 3. Dynamic Graph Evolution
- **Growth**: New memories and relationships added continuously
- **Pruning**: Old, low-importance memories removed automatically
- **Optimization**: Relationship strengths updated based on usage

### 4. Tool Integration
- **Web Search**: DuckDuckGo integration for current information
- **Calculator**: Mathematical computations
- **Extensible**: Easy to add new tools

## 📊 Visualization

The agent provides several visualization options:

### Graph Visualization
```python
from visualization import GraphVisualizer
visualizer = GraphVisualizer()
fig = visualizer.visualize_graph()
```

### Memory Reports
Generates comprehensive text reports about memory structure and statistics.

### Neo4j Browser Integration
Export Cypher queries for advanced visualization in Neo4j Browser.

## 🔧 Configuration Options

### Memory Configuration
```python
# In config.py or .env
MAX_MEMORY_NODES=10000          # Maximum nodes in graph
MEMORY_RETENTION_DAYS=30        # Days to keep memories
PRUNING_THRESHOLD=0.3           # Importance threshold for pruning
```

### Model Configuration
```python
DEFAULT_MODEL=openai:gpt-4o     # LLM model to use
TEMPERATURE=0.7                 # Response creativity
MAX_TOKENS=4000                 # Maximum response length
```

## 🧪 Example Interactions

### Basic Conversation
```
👤 You: What is artificial intelligence?
🤖 Daniel: Artificial intelligence (AI) refers to the simulation of human intelligence in machines...
```

### Web Search Integration
```
👤 You: What are the latest developments in AI?
🤖 Daniel: Let me search for the latest AI developments... 
[Executes web search and provides current information]
```

### Memory Recall
```
👤 You: What did we discuss earlier?
🤖 Daniel: Earlier, you asked about artificial intelligence, and we discussed...
[Retrieves and references previous conversations]
```

### Mathematical Calculations
```
👤 You: Calculate the square root of 144
🤖 Daniel: The square root of 144 is 12.
```

## 📁 Project Structure

```
Daniel v1.0/
├── agent/                  # LangGraph agent implementation
│   ├── graph_agent.py    # Main agent workflow
│   └── state.py          # Agent state management
├── memory/                # Neo4j graph memory
│   └── graph_memory.py   # Memory management
├── tools/                 # External tool integrations
│   └── tools.py          # Web search, calculator, etc.
├── visualization/         # Graph visualization
│   └── graph_viz.py      # Visualization tools
├── utils/                 # Utility functions
│   └── helpers.py        # Helper functions
├── config.py             # Configuration management
├── main.py               # Main application entry point
└── requirements.txt      # Python dependencies
```

## 🔍 Advanced Features

### Custom Tool Integration
```python
# Add new tools to tools/tools.py
class CustomTool:
    def execute(self, **kwargs):
        # Tool implementation
        pass

# Register in ToolManager
tool_manager.tools["custom_tool"] = CustomTool()
```

### Memory Relationship Types
- `RELATES_TO`: General relationships
- `CAUSED_BY`: Causal relationships
- `DISCOVERED`: Information discovery
- `USED_TOOLS`: Tool usage relationships

### Graph Analysis
```python
from visualization import GraphVisualizer
visualizer = GraphVisualizer()
analysis = visualizer.analyze_graph_structure()
```

## 🚨 Troubleshooting

### Common Issues

**Neo4j Connection Failed**
- Verify Neo4j is running: `http://localhost:7474`
- Check credentials in `.env` file
- Ensure port 7687 is not blocked

**LLM API Errors**
- Verify API keys are correct
- Check API rate limits
- Ensure sufficient API credits

**Memory Issues**
- Monitor graph size: use `/stats` command
- Run pruning: automatic every 10 interactions
- Clear if needed: `/clear` command

**Tool Failures**
- DuckDuckGo search may be rate-limited
- Check internet connectivity
- Review logs for specific errors

### Debug Mode
```bash
python main.py --log-level DEBUG
```

## 🤝 Contributing

### Adding New Memory Types
1. Extend `MemoryNode` class
2. Add methods to `GraphMemoryManager`
3. Update visualization colors

### Adding New Tools
1. Create tool class in `tools/tools.py`
2. Register in `ToolManager`
3. Add LangChain-compatible wrapper function

### Extending Visualization
1. Add new visualization methods to `GraphVisualizer`
2. Update color schemes and layouts
3. Add new analysis metrics

## 📈 Performance Considerations

### Memory Management
- Graph automatically pruned every 10 interactions
- Configurable retention policies
- Relationship strength decay over time

### Scalability
- Neo4j handles millions of nodes efficiently
- Indexed searches for fast retrieval
- Configurable limits to prevent runaway growth

### Optimization Tips
- Monitor graph size regularly
- Adjust pruning thresholds based on usage
- Use specific queries instead of broad searches

## 🔮 Future Enhancements

### Planned Features
- **Vector Embeddings**: Semantic similarity search
- **Multi-modal Memory**: Support for images, audio
- **Collaborative Memory**: Shared memory across agents
- **Advanced Reasoning**: Chain-of-thought and tree-of-thought
- **Web Dashboard**: Interactive visualization interface

### Model Compatibility
Currently optimized for GPT-4 and Claude 3.5 Sonnet. Future versions will support:
- Local models (Llama, Mistral)
- Specialized reasoning models
- Multi-model ensembles

## 📄 License

This project is provided as an educational example. Please ensure compliance with all API terms of service when using with external services.

## 🙏 Acknowledgments

- **LangGraph**: Powerful workflow orchestration
- **Neo4j**: Excellent graph database platform
- **DuckDuckGo**: Privacy-focused search
- **OpenAI/Anthropic**: Advanced language models

---

**Note**: This is Daniel v1.0 - a sophisticated but educational implementation. For production use, consider additional security, monitoring, and scalability measures.

## 🆚 Model Recommendations

**For this project, both Claude Sonnet 3.5 and GPT-4o are excellent choices:**

### Claude 3.5 Sonnet (Current Choice)
✅ **Strengths for this project:**
- Excellent at structured reasoning and planning
- Strong code generation and debugging capabilities
- Good at following complex instructions
- Handles long contexts well (important for memory integration)

### GPT-4o Alternative
✅ **Also excellent for:**
- Fast inference times
- Strong tool integration
- Good balance of capabilities
- Wide ecosystem support

**Recommendation**: Claude 3.5 Sonnet is ideal for the sophisticated reasoning required in this graph-based agent, but GPT-4o would also work excellently. The modular design allows easy switching between models.
