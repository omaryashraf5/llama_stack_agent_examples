"""
Advanced Llama Stack Agent Examples.

This script demonstrates:
1. RAG (Retrieval-Augmented Generation) with vector memory
2. Tool calling and function execution
3. Multi-turn conversations with memory
4. Web search integration
5. Custom tool definitions

Requirements:
- Llama Stack server running (llama stack run starter --port 8321)
- Ollama running with a model available
"""

import asyncio
import json
from typing import Any, Dict, List

from llama_stack_client import LlamaStackClient
from llama_stack_client.types import AgentConfig, SamplingParams, UserMessage


# ============================================================================
# Example 1: Agent with Custom Tools (Function Calling)
# ============================================================================

def example_1_tool_calling():
    """Demonstrate agent with custom tool definitions."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Agent with Custom Tools (Function Calling)")
    print("=" * 70)

    client = LlamaStackClient(base_url="http://localhost:8321")

    # Define custom tools
    tools = [
        {
            "tool_name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["location"]
            }
        },
        {
            "tool_name": "calculate",
            "description": "Perform mathematical calculations",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate"
                    }
                },
                "required": ["expression"]
            }
        }
    ]

    # Create agent with tools
    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",
        instructions="You are a helpful assistant with access to tools. Use them when needed.",
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=2048,
        ),
        tools=tools,
        tool_choice="auto",
        tool_prompt_format="json",
    )

    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"✓ Created agent with tools: {agent_id}")
    except Exception as e:
        print(f"Agent creation note: {e}")
        agent_id = "tool_agent"

    # Create session
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="tool_calling_session"
    )
    session_id = session.session_id
    print(f"✓ Created session: {session_id}")

    # Test tool calling
    test_queries = [
        "What's the weather like in San Francisco?",
        "Calculate 15 * 23 + 47",
    ]

    for query in test_queries:
        print(f"\n📝 User: {query}")

        messages = [UserMessage(content=query, role="user")]

        turn_stream = client.alpha.agents.turn.create(
            agent_id=agent_id,
            session_id=session_id,
            messages=messages,
            stream=True,
        )

        print("🤖 Assistant: ", end='')

        for chunk in turn_stream:
            if chunk and hasattr(chunk, 'event') and chunk.event:
                payload = chunk.event.payload
                if not payload:
                    continue

                if hasattr(payload, 'event_type'):
                    if payload.event_type == "step_progress":
                        if hasattr(payload, 'tool_call'):
                            tool_call = payload.tool_call
                            tool_calls.append(tool_call)
                            print(f"\n  🔧 Tool call: {tool_call.tool_name}")
                            print(f"     Arguments: {tool_call.arguments}")

                        # Text is in payload.delta.text
                        if hasattr(payload, 'delta') and payload.delta:
                            if hasattr(payload.delta, 'text') and payload.delta.text:
                                print(payload.delta.text, end='', flush=True)

        print()  # Newline after response

    # Cleanup
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)
    print("\n✓ Session cleaned up")


# ============================================================================
# Example 2: RAG with Vector Memory
# ============================================================================

def example_2_rag_with_memory():
    """Demonstrate RAG with vector memory for knowledge retrieval."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: RAG with Vector Memory")
    print("=" * 70)

    client = LlamaStackClient(base_url="http://localhost:8321")

    # Sample knowledge base documents
    documents = [
        {
            "doc_id": "doc1",
            "content": "Llama Stack is Meta's comprehensive framework for building LLM applications. "
                      "It provides standardized APIs for inference, safety, agents, and more.",
            "metadata": {"category": "framework", "source": "docs"}
        },
        {
            "doc_id": "doc2",
            "content": "Pydantic is a data validation library that uses Python type annotations. "
                      "It provides runtime type checking and data validation.",
            "metadata": {"category": "library", "source": "docs"}
        },
        {
            "doc_id": "doc3",
            "content": "RAG (Retrieval-Augmented Generation) combines information retrieval with "
                      "language generation to provide more accurate and contextual responses.",
            "metadata": {"category": "technique", "source": "docs"}
        },
    ]

    print(f"📚 Knowledge base: {len(documents)} documents")

    # Note: In a real implementation, you would:
    # 1. Create a vector database/memory bank
    # 2. Embed documents using client.alpha.memory.insert()
    # 3. Configure agent to use the memory bank

    # For this example, we'll simulate by including context in the prompt
    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",
        instructions=(
            "You are a helpful AI assistant with access to a knowledge base. "
            "When answering questions, use the provided context from the knowledge base. "
            "If the context doesn't contain relevant information, say so."
        ),
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=2048,
        ),
        tool_choice="auto",
    )

    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"✓ Created RAG agent: {agent_id}")
    except Exception as e:
        print(f"Agent note: {e}")
        agent_id = "rag_agent"

    # Create session
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="rag_session"
    )
    session_id = session.session_id
    print(f"✓ Created session: {session_id}")

    # Query with context
    query = "What is Llama Stack and what does it provide?"

    # Simulate retrieval (in production, use vector search)
    relevant_docs = [doc for doc in documents if "llama stack" in doc["content"].lower()]
    context = "\n\n".join([f"Document {i+1}:\n{doc['content']}"
                           for i, doc in enumerate(relevant_docs)])

    # Create prompt with retrieved context
    prompt_with_context = f"""Context from knowledge base:
{context}

Question: {query}

Please answer based on the provided context."""

    print(f"\n📝 Query: {query}")
    print(f"📄 Retrieved {len(relevant_docs)} relevant document(s)")
    print("\n🤖 Answer: ", end='')

    messages = [UserMessage(content=prompt_with_context, role="user")]

    turn_stream = client.alpha.agents.turn.create(
        agent_id=agent_id,
        session_id=session_id,
        messages=messages,
        stream=True,
    )

    for chunk in turn_stream:
        if chunk and hasattr(chunk, 'event') and chunk.event:
            payload = chunk.event.payload
            if payload and hasattr(payload, 'event_type'):
                if payload.event_type == "step_progress":
                    # Text is in payload.delta.text
                    if hasattr(payload, 'delta') and payload.delta:
                        if hasattr(payload.delta, 'text') and payload.delta.text:
                            print(payload.delta.text, end='', flush=True)

    print()

    # Cleanup
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)
    print("\n✓ Session cleaned up")


# ============================================================================
# Example 3: Multi-Turn Conversation with Memory
# ============================================================================

def example_3_multi_turn_conversation():
    """Demonstrate multi-turn conversation with context retention."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Multi-Turn Conversation with Memory")
    print("=" * 70)

    client = LlamaStackClient(base_url="http://localhost:8321")

    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",
        instructions="You are a helpful assistant that remembers context from previous messages.",
        enable_session_persistence=True,
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=1024,
        ),
    )

    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"✓ Created agent: {agent_id}")
    except Exception as e:
        print(f"Agent note: {e}")
        agent_id = "conversation_agent"

    # Create session
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="multi_turn_session"
    )
    session_id = session.session_id
    print(f"✓ Created session with memory: {session_id}")

    # Conversation turns that build on each other
    conversation_turns = [
        "My name is Alice and I'm learning about AI.",
        "What are some good resources for beginners?",
        "Can you remind me what my name is?",
        "Thanks! What was I learning about again?",
    ]

    for i, query in enumerate(conversation_turns, 1):
        print(f"\n--- Turn {i} ---")
        print(f"👤 User: {query}")

        messages = [UserMessage(content=query, role="user")]

        turn_stream = client.alpha.agents.turn.create(
            agent_id=agent_id,
            session_id=session_id,
            messages=messages,
            stream=True,
        )

        print("🤖 Assistant: ", end='')

        for chunk in turn_stream:
            if chunk and hasattr(chunk, 'event') and chunk.event:
                payload = chunk.event.payload
                if payload and hasattr(payload, 'event_type'):
                    if payload.event_type == "step_progress":
                        # Text is in payload.delta.text
                        if hasattr(payload, 'delta') and payload.delta:
                            if hasattr(payload.delta, 'text') and payload.delta.text:
                                print(payload.delta.text, end='', flush=True)

        print()

    # Show conversation history
    print("\n" + "-" * 70)
    print("Conversation History:")

    history = client.alpha.agents.session.retrieve(
        agent_id=agent_id,
        session_id=session_id
    )

    print(f"Total turns: {len(history.turns)}")

    # Cleanup
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)
    print("\n✓ Session cleaned up")


# ============================================================================
# Example 4: Complex Tool with Error Handling
# ============================================================================

def example_4_complex_tools():
    """Demonstrate complex tool usage with error handling."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Complex Tools with Error Handling")
    print("=" * 70)

    client = LlamaStackClient(base_url="http://localhost:8321")

    # Define more complex tools
    tools = [
        {
            "tool_name": "search_database",
            "description": "Search a database of products",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "books", "clothing"],
                        "description": "Product category"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 10
                    }
                },
                "required": ["query"]
            }
        },
        {
            "tool_name": "analyze_sentiment",
            "description": "Analyze the sentiment of text",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to analyze"
                    }
                },
                "required": ["text"]
            }
        }
    ]

    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",
        instructions=(
            "You are an AI assistant with database search and sentiment analysis capabilities. "
            "Use the tools when appropriate. If a tool fails, explain the error to the user."
        ),
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=2048,
        ),
        tools=tools,
        tool_choice="auto",
        tool_prompt_format="json",
    )

    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"✓ Created agent with complex tools: {agent_id}")
    except Exception as e:
        print(f"Agent note: {e}")
        agent_id = "complex_tool_agent"

    # Create session
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="complex_tools_session"
    )
    session_id = session.session_id
    print(f"✓ Created session: {session_id}")

    query = "Search for laptops in the electronics category and analyze the sentiment of this review: 'This laptop is amazing!'"

    print(f"\n📝 Query: {query}")
    print("\n🤖 Response:")

    messages = [UserMessage(content=query, role="user")]

    turn_stream = client.alpha.agents.turn.create(
        agent_id=agent_id,
        session_id=session_id,
        messages=messages,
        stream=True,
    )

    tool_calls = []

    for chunk in turn_stream:
        if chunk and hasattr(chunk, 'event') and chunk.event:
            payload = chunk.event.payload
            if not payload:
                continue

            if hasattr(payload, 'event_type'):
                event_type = payload.event_type

                if event_type == "step_progress":
                    if hasattr(payload, 'tool_call'):
                        tool_call = payload.tool_call
                        tool_calls.append(tool_call)
                        print(f"\n🔧 Tool: {tool_call.tool_name}")
                        print(f"   Args: {json.dumps(tool_call.arguments, indent=2)}")

                    # Text is in payload.delta.text
                    if hasattr(payload, 'delta') and payload.delta:
                        if hasattr(payload.delta, 'text') and payload.delta.text:
                            print(payload.delta.text, end='', flush=True)

    print()

    if tool_calls:
        print(f"\n✓ Total tool calls made: {len(tool_calls)}")

    # Cleanup
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)
    print("\n✓ Session cleaned up")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("ADVANCED LLAMA STACK AGENT EXAMPLES")
    print("=" * 70)
    print("\nThese examples demonstrate:")
    print("  1. Tool calling and function execution")
    print("  2. RAG with vector memory")
    print("  3. Multi-turn conversations with context")
    print("  4. Complex tools with error handling")
    print("\nMake sure:")
    print("  - Llama Stack server is running: llama stack run starter --port 8321")
    print("  - Ollama is running: ollama serve")
    print("  - Model is available: ollama pull llama3.1:8b")

    try:
        # Run examples
        example_1_tool_calling()

        input("\n\nPress Enter to continue to Example 2 (RAG)...")
        example_2_rag_with_memory()

        input("\n\nPress Enter to continue to Example 3 (Multi-turn)...")
        example_3_multi_turn_conversation()

        input("\n\nPress Enter to continue to Example 4 (Complex Tools)...")
        example_4_complex_tools()

        print("\n" + "=" * 70)
        print("✓ All examples completed successfully!")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n\n⚠️  Examples interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        print("\nMake sure:")
        print("  1. Llama Stack server is running on port 8321")
        print("  2. Ollama is running with a model available")


if __name__ == "__main__":
    main()
