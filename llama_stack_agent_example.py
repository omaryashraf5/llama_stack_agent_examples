"""
Example: Using Llama Stack Agent with Client.

This demonstrates how to use the Agent API from llama-stack-client
to interact with a running Llama Stack server.
"""

import asyncio
from llama_stack_client import LlamaStackClient
from llama_stack_client.types import UserMessage


async def main():
    """Run agent example."""

    # Initialize client pointing to your Llama Stack server
    client = LlamaStackClient(
        base_url="http://localhost:8321",
    )

    print("Creating agent...")

    # First, create the agent configuration
    from llama_stack_client.types import AgentConfig, SamplingParams

    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",  # Adjust based on your setup
        instructions="You are a helpful AI assistant that can answer questions and help with tasks.",
        enable_session_persistence=True,
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=1024,
        ),
        tool_choice="auto",
        tool_prompt_format="json",
    )

    # Create the agent
    try:
        agent = client.alpha.agents.create(agent_config=agent_config)
        agent_id = agent.agent_id
        print(f"Created agent: {agent_id}")
    except Exception as e:
        print(f"Note: {e}")
        # If agent already exists, try to use existing one
        agent_id = "my_agent"

    print("\nCreating agent session...")

    # Create agent session (note: 'session' is singular in v0.3.0)
    session_response = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="example_session"
    )

    session_id = session_response.session_id
    print(f"Created session: {session_id}")

    # Create a turn (send a message) with streaming enabled
    print("\nSending message to agent...")

    messages = [
        UserMessage(
            content="What is the capital of France? Please explain briefly.",
            role="user"
        )
    ]

    # Agent turns must be streamed in v0.3.0rc2
    turn_stream = client.alpha.agents.turn.create(
        agent_id=agent_id,
        session_id=session_id,
        messages=messages,
        stream=True,  # Streaming is required
    )

    print("\nAgent response (streaming):")

    # Stream the response
    output_text = ""
    for chunk in turn_stream:
        # Skip None chunks
        if chunk is None:
            continue

        # Check if chunk has event attribute
        if not hasattr(chunk, 'event'):
            continue

        event = chunk.event

        # Skip if event or payload is None
        if event is None or not hasattr(event, 'payload') or event.payload is None:
            continue

        payload = event.payload

        # Check if payload has event_type
        if not hasattr(payload, 'event_type'):
            continue

        event_type = payload.event_type

        if event_type == "turn_start":
            if hasattr(payload, 'turn_id'):
                turn_id = payload.turn_id
                print(f"Turn started: {turn_id}")

        elif event_type == "step_start":
            if hasattr(payload, 'step_type'):
                print(f"\n[Step started: {payload.step_type}]")

        elif event_type == "step_progress":
            # Text is in payload.delta.text
            if hasattr(payload, 'delta') and payload.delta:
                if hasattr(payload.delta, 'text') and payload.delta.text:
                    text = payload.delta.text
                    print(text, end='', flush=True)
                    output_text += text

        elif event_type == "step_complete":
            print(f"\n[Step complete]")

        elif event_type == "turn_complete":
            print("\n\n[Turn completed!]")
            if hasattr(payload, 'turn'):
                turn = payload.turn
                if turn and hasattr(turn, 'output_message') and turn.output_message:
                    print(f"Final output: {turn.output_message.content}")

    if output_text:
        print(f"\n\nFull response captured: {len(output_text)} characters")
    else:
        print("\n\nNote: No text was captured from streaming (this may be expected)")

    # Get session history
    print("\n\nFetching session history...")
    history = client.alpha.agents.session.retrieve(
        agent_id=agent_id,
        session_id=session_id
    )

    print(f"Session turns: {len(history.turns)}")
    for i, turn in enumerate(history.turns):
        print(f"\nTurn {i+1}:")
        print(f"  Input: {turn.input_messages[0].content if turn.input_messages else 'N/A'}")
        print(f"  Output: {turn.output_message.content if turn.output_message else 'N/A'}")

    # Clean up - delete session
    print("\n\nCleaning up...")
    client.alpha.agents.session.delete(
        agent_id=agent_id,
        session_id=session_id
    )
    print("Session deleted.")


async def agent_with_tools_example():
    """Example of using agent with tools."""

    client = LlamaStackClient(base_url="http://localhost:8321")

    # Create agent with tools
    agent_config = {
        "model": "ollama/llama3.3:70b",
        "instructions": "You are a helpful assistant with access to tools.",
        "tools": [
            {
                "type": "brave_search",
                "brave_search": {
                    "api_key": "your_brave_api_key_here"  # Set if you have one
                }
            }
        ],
        "tool_choice": "auto",
    }

    # Create session (note: 'session' is singular in v0.3.0)
    session = client.alpha.agents.session.create(
        agent_id="tool_agent",
        session_name="tool_session"
    )

    # Ask a question that requires search
    messages = [
        UserMessage(
            content="What are the latest developments in AI in 2024?",
            role="user"
        )
    ]

    response = client.alpha.agents.turn.create(
        agent_id="tool_agent",
        session_id=session.session_id,
        messages=messages
    )

    # Process response
    for chunk in response:
        if hasattr(chunk, 'event'):
            print(f"Event: {chunk.event.payload.event_type}")
            if chunk.event.payload.event_type == "tool_execution":
                print(f"  Tool called: {chunk.event.payload.tool_name}")
                print(f"  Tool result: {chunk.event.payload.tool_response}")


if __name__ == "__main__":
    print("=" * 60)
    print("Llama Stack Agent Example")
    print("=" * 60)
    print("\nMake sure Llama Stack server is running on http://localhost:8321")
    print("Start it with: llama stack run starter --port 8321\n")

    try:
        asyncio.run(main())
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure:")
        print("1. Llama Stack server is running: llama stack run starter --port 8321")
        print("2. Ollama is running: ollama serve")
        print("3. You have the correct model available")
