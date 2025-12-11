from email import message
import re
import json
from dotenv import load_dotenv
from typing import Callable

from langchain.agents.middleware import wrap_model_call, PIIMiddleware, ModelRequest, ModelResponse
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage

load_dotenv()

def _redact_text(text: str) -> str:
    """Redact common PII from text."""
    if not text:
        return text

    # Email
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[REDACTED_EMAIL]', text)

    # SSN: 123-45-6789 or 123456789
    text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[REDACTED_SSN]', text)
    text = re.sub(r'\b\d{9}\b', '[REDACTED_SSN]', text)

    # Phone numbers (simple US-centric)
    text = re.sub(
        r'\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b',
        '[REDACTED_PHONE]',
        text,
    )

    # Credit-card-like sequences: 13-16 digits (allow spaces/dashes)
    def cc_replacer(match):
        digits = re.sub(r'\D', '', match.group(0))
        if 13 <= len(digits) <= 16:
            return '[REDACTED_CREDIT_CARD]'
        return match.group(0)

    text = re.sub(r'\b(?:\d[ -]*?){13,19}\b', cc_replacer, text)

    return text


@wrap_model_call
def pii_redact_middleware(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    msgs = list(request.messages) or []
    if not msgs:
        return handler(request)

    redacted = []
    for m in msgs:
        if isinstance(m, dict):
            content = m.get("content")
            new_content = _redact_text(content) if isinstance(content, str) else content
            nm = dict(m)
            nm["content"] = new_content
        else:
            content = getattr(m, "content", None)
            new_content = _redact_text(content) if isinstance(content, str) else content
            # preserve metadata if present
            kwargs = {}
            for attr in ("additional_kwargs", "response_metadata", "tool_calls", "name", "role"):
                if hasattr(m, attr):
                    kwargs[attr] = getattr(m, attr)
            nm = m.__class__(content=new_content, **kwargs)
        redacted.append(nm)

    # Optional: log the redacted messages, not the originals
    print(f"🔒 Redacted messages: {redacted}")
    return handler(request.override(messages=redacted))

agent = create_agent(
    model="gpt-4o",
    # middleware=[pii_redact_middleware],
    middleware=[
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
    ],
)

if __name__ == "__main__":
    messages = []

    print("=" * 60)
    print("Agent with PII Redaction")
    print("=" * 60)

    user_input = input(f"You: ").strip()

    messages.append(HumanMessage(content=user_input))

    try:
        # Send all messages to the agent
        # The middleware will automatically compress old messages if needed
        response = agent.invoke({"messages": messages})

        # Get the agent's response (the last message in the response)
        agent_response = response["messages"][-1].content
        
        # Add the agent's response to our conversation history
        messages.append(AIMessage(content=agent_response))
        
        # Show the agent's response and current message count
        print(f"\n🤖 Agent: {agent_response}\n")

    except Exception as e:
        # If something goes wrong, show the error
        print(f"❌ Error: {e}\n")


# Test case
# Hello, my email is john.doe@example.com and my credit card  is 4111 1111 1111 1111. 