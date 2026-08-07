"""
Integration tests for the not-yet-built `src/agents/coordinator_agent.py`
(Module 2), run against the REAL local MCP server AND the REAL OpenAI API
(default `openai/gpt-4o` via ADK's `LiteLlm`) for BOTH the Coordinator and
the Data Agent it wraps.

Unlike tests/unit/test_coordinator_agent.py (scripted FakeLlm for both
agents), everything here is built with NO `model=` override, so the real
model itself must decide -- on its own -- whether a given request needs
customer data and, if so, delegate to the auto-exposed `customer_data_agent`
tool. This proves the Module 2 design (a mode='chat' Coordinator with
sub_agents=[data_agent] and no direct tools) actually works end to end, not
just against a scripted script.

Requires OPENAI_API_KEY (loaded from a gitignored .env at the repo root by
tests/integration/conftest.py). The whole module is skipped if that key
isn't set. Real, metered API calls -- kept to 2 focused scenarios by design,
mirroring tests/integration/test_data_agent_mcp.py's pattern (rate-limit
retry via agents.mcp_support.with_rate_limit_retry).
"""

import os
from types import SimpleNamespace

import pytest
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import mcp_support
from agents.coordinator_agent import build_coordinator_agent
from agents.data_agent import build_data_agent
from agents.mcp_support import with_rate_limit_retry
from agents.tracing import ToolCallTracer

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY"
)


# ---------------------------------------------------------------------------
# Test harness: drive the real-model Coordinator directly (it's mode='chat',
# so -- like the unit tests -- no throwaway harness-parent wrapper needed.
# ---------------------------------------------------------------------------

def _payload(record: dict) -> dict:
    """Decode the JSON payload the real MCP server embedded in a tracer
    record's raw `result` dict, reusing mcp_support.parse_tool_payload
    (which expects an object exposing `.response`, so wrap the raw dict)."""
    return mcp_support.parse_tool_payload(SimpleNamespace(response=record["result"]))


async def _ask(coordinator, question: str):
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="coordinator_integration", user_id="test_user", session_id="test_session"
    )
    runner = Runner(
        agent=coordinator,
        session_service=session_service,
        app_name="coordinator_integration",
    )
    content = types.Content(role="user", parts=[types.Part(text=question)])
    return list(
        runner.run(user_id="test_user", session_id="test_session", new_message=content)
    )


def _final_text(events) -> str:
    chunks = []
    for event in events:
        content = getattr(event, "content", None)
        if not content or not content.parts:
            continue
        for part in content.parts:
            if getattr(part, "text", None):
                chunks.append(part.text)
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# 1. Customer-data request: real model delegates, real data agent queries
# ---------------------------------------------------------------------------

class TestRealModelDelegatesForCustomerData:
    async def test_customer_3_details_delegates_and_answers_correctly(
        self, mcp_server_url
    ):
        data_tracer = ToolCallTracer()
        data_agent = build_data_agent(mcp_server_url, data_tracer)

        coordinator_tracer = ToolCallTracer()
        coordinator = build_coordinator_agent(data_agent, coordinator_tracer)

        events = await with_rate_limit_retry(
            _ask, coordinator, "What are the details for customer 3?"
        )

        # The Coordinator itself recorded a handoff into customer_data_agent.
        coordinator_tool_names = [r["tool_name"] for r in coordinator_tracer.get_records()]
        assert "customer_data_agent" in coordinator_tool_names

        # The wrapped Data Agent actually queried the real database.
        data_tool_names = [r["tool_name"] for r in data_tracer.get_records()]
        assert "get_customer" in data_tool_names

        get_records = [r for r in data_tracer.get_records() if r["tool_name"] == "get_customer"]
        payload = _payload(get_records[-1])
        assert payload["success"] is True
        assert payload["customer"]["id"] == 3
        assert payload["customer"]["name"] == "Carol White"

        final_text = _final_text(events)
        assert "carol" in final_text.lower()


# ---------------------------------------------------------------------------
# 2. Non-customer-data request: real model answers directly, no delegation
# ---------------------------------------------------------------------------

class TestRealModelSkipsDelegationForUnrelatedRequests:
    async def test_arithmetic_question_does_not_delegate(self, mcp_server_url):
        data_tracer = ToolCallTracer()
        data_agent = build_data_agent(mcp_server_url, data_tracer)

        coordinator_tracer = ToolCallTracer()
        coordinator = build_coordinator_agent(data_agent, coordinator_tracer)

        events = await with_rate_limit_retry(_ask, coordinator, "What is 2 + 2?")

        # No delegation happened on either side of the handoff.
        assert coordinator_tracer.get_records() == []
        assert data_tracer.get_records() == []

        final_text = _final_text(events)
        assert final_text.strip() != ""
        assert "4" in final_text
