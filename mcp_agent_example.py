"""
Llama Stack Agent with MCP (Model Context Protocol) Tool Example.

This demonstrates how to create an agent that uses MCP-compatible tools.
MCP is a protocol that allows AI models to connect to external tools and data sources.

This example shows:
1. Defining MCP-compatible tools
2. Creating an agent that can use these tools
3. Handling tool execution and responses

Requirements:
- Llama Stack server running (llama stack run starter --port 8321)
- Ollama running with a model available
"""

import json
from typing import Any, Dict

from llama_stack_client import LlamaStackClient
from llama_stack_client.types import AgentConfig, SamplingParams, UserMessage


def create_mcp_tools() -> list:
    """
    Create MCP-compatible tool definitions.

    MCP tools follow a standardized schema that allows AI models
    to understand what capabilities are available and how to use them.
    """

    # Example 1: Weather tool (simulates fetching weather data)
    weather_tool = {
        "tool_name": "get_weather",
        "description": "Get current weather information for a specified location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City and state/country, e.g., 'San Francisco, CA' or 'London, UK'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit to use",
                    "default": "fahrenheit"
                }
            },
            "required": ["location"]
        }
    }

    # Example 2: Code execution tool (simulates running code)
    code_execution_tool = {
        "tool_name": "execute_code",
        "description": "Execute Python code and return the result",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute"
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum execution time in seconds",
                    "default": 5
                }
            },
            "required": ["code"]
        }
    }

    # Example 3: Database query tool (simulates querying a database)
    database_tool = {
        "tool_name": "query_database",
        "description": "Query a database using natural language or SQL",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query or SQL statement"
                },
                "database": {
                    "type": "string",
                    "description": "Database name to query",
                    "default": "main"
                }
            },
            "required": ["query"]
        }
    }

    # Example 4: File system tool (simulates file operations)
    filesystem_tool = {
        "tool_name": "read_file",
        "description": "Read contents of a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read"
                },
                "encoding": {
                    "type": "string",
                    "description": "File encoding",
                    "default": "utf-8"
                }
            },
            "required": ["path"]
        }
    }

    # Example 5: Web search tool (simulates web search)
    search_tool = {
        "tool_name": "web_search",
        "description": "Search the web for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return",
                    "default": 5
                }
            },
            "required": ["query"]
        }
    }

    return [
        weather_tool,
        code_execution_tool,
        database_tool,
        filesystem_tool,
        search_tool
    ]


def simulate_tool_execution(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Simulate tool execution.

    In a real implementation, this would:
    - Actually call external APIs
    - Execute code in a sandbox
    - Query real databases
    - Perform file operations
    - Make web search requests

    For this example, we return simulated responses.
    """

    if tool_name == "get_weather":
        location = arguments.get("location", "Unknown")
        unit = arguments.get("unit", "fahrenheit")
        temp = "72°F" if unit == "fahrenheit" else "22°C"
        return json.dumps({
            "location": location,
            "temperature": temp,
            "condition": "Partly cloudy",
            "humidity": "65%",
            "wind": "10 mph NW"
        })

    elif tool_name == "execute_code":
        code = arguments.get("code", "")
        # In real implementation, would use a sandbox like docker or pyodide
        return json.dumps({
            "status": "success",
            "output": f"Code execution simulated for: {code[:50]}...",
            "execution_time": "0.15s"
        })

    elif tool_name == "query_database":
        query = arguments.get("query", "")
        return json.dumps({
            "status": "success",
            "rows": [
                {"id": 1, "name": "Alice", "email": "alice@example.com"},
                {"id": 2, "name": "Bob", "email": "bob@example.com"}
            ],
            "row_count": 2
        })

    elif tool_name == "read_file":
        path = arguments.get("path", "")
        return json.dumps({
            "status": "success",
            "content": f"Simulated content of file: {path}",
            "size": "1024 bytes"
        })

    elif tool_name == "web_search":
        query = arguments.get("query", "")
        num_results = arguments.get("num_results", 5)
        return json.dumps({
            "status": "success",
            "results": [
                {"title": f"Result {i+1}", "url": f"https://example.com/{i+1}",
                 "snippet": f"Information about {query}"}
                for i in range(num_results)
            ]
        })

    return json.dumps({"error": "Unknown tool"})


def main():
    """Main function to demonstrate MCP tool usage."""

    print("=" * 70)
    print("LLAMA STACK AGENT WITH MCP TOOLS")
    print("=" * 70)

    # Initialize client
    client = LlamaStackClient(base_url="http://localhost:8321")

    # Create MCP tools
    tools = create_mcp_tools()
    print(f"\n✓ Created {len(tools)} MCP tools:")
    for tool in tools:
        print(f"  - {tool['tool_name']}: {tool['description']}")

    # Create agent with MCP tools
    print("\n📝 Creating agent with MCP tools...")

    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",  # Adjust based on your setup
        instructions=(
            "You are a helpful AI assistant with access to various tools through MCP "
            "(Model Context Protocol). You can:\n"
            "- Check weather information\n"
            "- Execute Python code\n"
            "- Query databases\n"
            "- Read files\n"
            "- Search the web\n\n"
            "When a user asks you to perform a task that requires one of these capabilities, "
            "use the appropriate tool. Always explain what tool you're using and why."
        ),
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=2048,
        ),
        tools=tools,
        tool_choice="auto",  # Let the model decide when to use tools
        tool_prompt_format="json",
    )

    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"✓ Created agent: {agent_id}")
    except Exception as e:
        print(f"Note: {e}")
        agent_id = "mcp_agent"

    # Create session
    print("\n📝 Creating agent session...")
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="mcp_tools_session"
    )
    session_id = session.session_id
    print(f"✓ Created session: {session_id}")

    # Example queries that should trigger tool usage
    example_queries = [
        "What's the weather like in New York City?",
        "Can you write and execute Python code to calculate the factorial of 5?",
        "Search the web for information about MCP protocol",
    ]

    for i, query in enumerate(example_queries, 1):
        print(f"\n{'=' * 70}")
        print(f"EXAMPLE {i}")
        print(f"{'=' * 70}")
        print(f"\n👤 User: {query}")

        messages = [UserMessage(content=query, role="user")]

        turn_stream = client.alpha.agents.turn.create(
            agent_id=agent_id,
            session_id=session_id,
            messages=messages,
            stream=True,
        )

        print("\n🤖 Assistant: ", end='')

        tool_calls_made = []

        for chunk in turn_stream:
            if chunk and hasattr(chunk, 'event') and chunk.event:
                payload = chunk.event.payload
                if not payload:
                    continue

                if hasattr(payload, 'event_type'):
                    event_type = payload.event_type

                    if event_type == "step_start":
                        if hasattr(payload, 'step_type'):
                            step_type = payload.step_type
                            if step_type == "tool_execution":
                                print(f"\n\n🔧 [Tool Execution Started]")

                    elif event_type == "step_progress":
                        # Check for tool calls
                        if hasattr(payload, 'tool_call') and payload.tool_call:
                            tool_call = payload.tool_call
                            tool_calls_made.append(tool_call)
                            print(f"\n\n  Tool: {tool_call.tool_name}")
                            print(f"  Arguments: {json.dumps(tool_call.arguments, indent=4)}")

                            # Simulate tool execution
                            result = simulate_tool_execution(
                                tool_call.tool_name,
                                tool_call.arguments
                            )
                            print(f"  Result: {result}\n")

                        # Print text deltas
                        if hasattr(payload, 'delta') and payload.delta:
                            if hasattr(payload.delta, 'text') and payload.delta.text:
                                print(payload.delta.text, end='', flush=True)

                    elif event_type == "step_complete":
                        if hasattr(payload, 'step_type'):
                            step_type = payload.step_type
                            if step_type == "tool_execution":
                                print(f"\n\n✓ [Tool Execution Complete]")

        print()

        if tool_calls_made:
            print(f"\n📊 Summary: Used {len(tool_calls_made)} tool(s) to answer the query")

        if i < len(example_queries):
            input("\nPress Enter to continue to next example...")

    # Cleanup
    print(f"\n{'=' * 70}")
    print("CLEANUP")
    print(f"{'=' * 70}")
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)
    print("✓ Session deleted")

    print(f"\n{'=' * 70}")
    print("MCP TOOLS DEMONSTRATION COMPLETE")
    print(f"{'=' * 70}")

    print("\n📚 Key Concepts Demonstrated:")
    print("  1. MCP Tool Definition - Standardized tool schemas")
    print("  2. Agent Configuration - Setting up agents with tools")
    print("  3. Tool Selection - Letting the model choose appropriate tools")
    print("  4. Tool Execution - Processing tool calls and responses")
    print("  5. Streaming Responses - Handling real-time agent output")

    print("\n💡 Next Steps:")
    print("  - Implement real tool execution (APIs, databases, etc.)")
    print("  - Add error handling and retry logic")
    print("  - Create custom MCP servers for your domain")
    print("  - Integrate with external MCP server implementations")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("  1. Llama Stack server is running: llama stack run starter --port 8321")
        print("  2. Ollama is running: ollama serve")
        print("  3. You have a model available (e.g., ollama pull llama3.3:70b)")
