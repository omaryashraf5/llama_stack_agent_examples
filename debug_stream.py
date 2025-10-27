"""
Debug script to see the actual structure of streaming responses.
"""

from llama_stack_client import LlamaStackClient
from llama_stack_client.types import AgentConfig, SamplingParams, UserMessage
import json


def debug_stream_structure():
    """Debug the actual structure of streaming responses."""

    client = LlamaStackClient(base_url="http://localhost:8321")

    # Create simple agent
    agent_config = AgentConfig(
        model="ollama/llama3.3:70b",
        instructions="You are a helpful assistant. Be concise.",
        sampling_params=SamplingParams(
            strategy={"type": "top_p", "temperature": 0.7, "top_p": 0.9},
            max_tokens=512,
        ),
    )

    agent = client.alpha.agents.create(agent_config=agent_config)
    agent_id = agent.agent_id
    print(f"Agent ID: {agent_id}")

    # Create session
    session = client.alpha.agents.session.create(
        agent_id=agent_id,
        session_name="debug_session"
    )
    session_id = session.session_id
    print(f"Session ID: {session_id}\n")

    # Simple query
    messages = [UserMessage(content="Say hello in one sentence.", role="user")]

    turn_stream = client.alpha.agents.turn.create(
        agent_id=agent_id,
        session_id=session_id,
        messages=messages,
        stream=True,
    )

    print("=" * 70)
    print("STREAMING CHUNKS:")
    print("=" * 70)

    chunk_count = 0
    response_text = ""

    for chunk in turn_stream:
        chunk_count += 1
        print(f"\n--- Chunk {chunk_count} ---")
        print(f"Type: {type(chunk)}")
        print(f"Chunk: {chunk}")

        if chunk is None:
            print("  -> None chunk")
            continue

        print(f"Chunk attributes: {[x for x in dir(chunk) if not x.startswith('_')]}")

        # Check for error field
        if hasattr(chunk, 'error'):
            error = chunk.error
            if error:
                print(f"  ❌ ERROR: {error}")

        if hasattr(chunk, 'event'):
            print(f"  event: {chunk.event}")
            if chunk.event:
                print(f"  event type: {type(chunk.event)}")
                print(f"  event attributes: {[x for x in dir(chunk.event) if not x.startswith('_')]}")

                if hasattr(chunk.event, 'payload'):
                    payload = chunk.event.payload
                    print(f"  payload: {payload}")
                    if payload:
                        print(f"  payload type: {type(payload)}")
                        print(f"  payload attributes: {[x for x in dir(payload) if not x.startswith('_')]}")

                        # Try to access all common fields
                        for attr in ['event_type', 'model_response_text_delta', 'text', 'content',
                                    'delta', 'text_delta', 'step_type', 'turn_id', 'tool_call',
                                    'tool_call_delta', 'tool_response']:
                            if hasattr(payload, attr):
                                val = getattr(payload, attr)
                                if val:  # Only print non-None/non-empty values
                                    print(f"    {attr}: {val}")

                                    # Capture text if it's a delta
                                    if attr == 'model_response_text_delta' and val:
                                        response_text += val
                                        print(f"      -> Captured delta: '{val}'")

        print("-" * 70)

    print(f"\n{'='*70}")
    print(f"Total chunks received: {chunk_count}")
    print(f"Total response text captured: '{response_text}'")
    print(f"Response length: {len(response_text)} characters")
    print(f"{'='*70}")

    print(f"\nTotal chunks received: {chunk_count}")

    # Cleanup
    client.alpha.agents.session.delete(agent_id=agent_id, session_id=session_id)


if __name__ == "__main__":
    try:
        debug_stream_structure()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
