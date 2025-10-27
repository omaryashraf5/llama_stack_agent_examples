# Llama Stack Agent Examples

A comprehensive collection of examples demonstrating how to build agents with Llama Stack, from basic usage to advanced features including MCP (Model Context Protocol) tools.

## 📚 What's Included

### 1. Basic Agent Example (`llama_stack_agent_example.py`)
- Simple agent creation and configuration
- Session management
- Streaming responses
- Session history retrieval

### 2. Advanced Agent Examples (`advanced_agent_examples.py`)
- **Multi-turn conversations** with context memory
- **RAG (Retrieval-Augmented Generation)** patterns
- **Tool calling** and function execution
- Complex tool definitions with error handling

### 3. MCP Tools Example (`mcp_agent_example.py`)
- MCP-compatible tool definitions
- Weather information retrieval
- Code execution simulation
- Database queries
- File system operations
- Web search integration

### 4. Complete Guide Notebook (`llama_stack_agents_complete_guide.ipynb`)
An all-in-one Jupyter notebook combining:
- Basic agent usage
- Advanced features (RAG, multi-turn conversations)
- MCP tools integration
- Educational structure with explanations

### 5. Debug Tools (`debug_stream.py`)
Utility script for debugging streaming responses and understanding the event structure.

## 🚀 Prerequisites

Before running these examples, ensure you have:

1. **Llama Stack Server** running:
   ```bash
   llama stack run starter --port 8321
   ```

2. **Ollama** running:
   ```bash
   ollama serve
   ```

3. **Model available**:
   ```bash
   ollama pull llama3.3:70b
   # or
   ollama pull llama3.1:8b
   ```

4. **Python environment** with dependencies:
   ```bash
   pip install llama-stack-client
   ```

## 📖 Usage

### Running Individual Examples

```bash
# Basic agent example
python llama_stack_agent_example.py

# Advanced features
python advanced_agent_examples.py

# MCP tools
python mcp_agent_example.py

# Debug streaming
python debug_stream.py
```

### Running the Notebook

1. Open `llama_stack_agents_complete_guide.ipynb` in Jupyter
2. Run cells sequentially from top to bottom
3. Each section is self-contained and can be run independently

## 🛠️ Configuration

The examples use the following default configuration:
- **Server URL**: `http://localhost:8321`
- **Model**: `ollama/llama3.3:70b`
- **Temperature**: 0.7
- **Top-P**: 0.9
- **Max Tokens**: 1024-2048

You can modify these settings in each example file.

## 🎯 Key Concepts Demonstrated

### Agent Configuration
- Model selection
- Instruction prompts
- Sampling parameters
- Session persistence
- Tool integration

### Streaming
- Real-time response streaming
- Event handling
- Delta text extraction
- Progress monitoring

### Tools & Functions
- Tool schema definition
- Automatic tool selection
- Tool execution handling
- Response processing

### Memory & Context
- Multi-turn conversations
- Session history
- Context retention
- RAG patterns

## 📝 Example Workflows

### Basic Q&A
```python
from llama_stack_client import LlamaStackClient
from llama_stack_client.types import AgentConfig, SamplingParams, UserMessage

client = LlamaStackClient(base_url="http://localhost:8321")

agent_config = AgentConfig(
    model="ollama/llama3.3:70b",
    instructions="You are a helpful AI assistant.",
    sampling_params=SamplingParams(
        strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
        max_tokens=1024,
    ),
)

agent = client.alpha.agents.create(agent_config=agent_config)
session = client.alpha.agents.session.create(
    agent_id=agent.agent_id,
    session_name="my_session"
)

messages = [UserMessage(content="Hello!", role="user")]
turn_stream = client.alpha.agents.turn.create(
    agent_id=agent.agent_id,
    session_id=session.session_id,
    messages=messages,
    stream=True,
)

for chunk in turn_stream:
    if chunk and hasattr(chunk, 'event') and chunk.event:
        payload = chunk.event.payload
        if payload and hasattr(payload, 'delta') and payload.delta:
            if hasattr(payload.delta, 'text') and payload.delta.text:
                print(payload.delta.text, end='', flush=True)
```

### Tool Usage
```python
tools = [
    {
        "tool_name": "get_weather",
        "description": "Get weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name"
                }
            },
            "required": ["location"]
        }
    }
]

agent_config = AgentConfig(
    model="ollama/llama3.3:70b",
    instructions="You can check weather using available tools.",
    tools=tools,
    tool_choice="auto",
    tool_prompt_format="json",
    sampling_params=SamplingParams(
        strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
        max_tokens=2048,
    ),
)
```

## 🔍 Troubleshooting

### Server Connection Issues
```bash
# Check if Llama Stack server is running
curl http://localhost:8321/health

# Check if Ollama is running
curl http://localhost:11434/api/tags
```

### Model Not Found
```bash
# List available models
ollama list

# Pull required model
ollama pull llama3.3:70b
```

### No Streaming Output
- Verify you're accessing `payload.delta.text` (not `payload.model_response_text_delta`)
- Check event type is `"step_progress"`
- Ensure streaming is enabled: `stream=True`

## 📚 Additional Resources

- [Llama Stack Documentation](https://llama-stack.readthedocs.io/)
- [Llama Stack GitHub](https://github.com/meta-llama/llama-stack)
- [MCP Protocol Specification](https://modelcontextprotocol.io/)
- [Ollama Documentation](https://ollama.ai/)

## 🤝 Contributing

Feel free to add more examples or improve existing ones! Some ideas:
- Real MCP server integration
- Vector database integration for RAG
- Multi-agent systems
- Production deployment examples
- Error handling patterns
- Testing frameworks

## 📄 License

These examples are provided as educational resources for learning Llama Stack.

## 🙏 Acknowledgments

Built with:
- **Llama Stack** - Meta's framework for LLM applications
- **Ollama** - Local LLM runtime
- **Python** - Programming language

---

**Happy Building! 🚀**
