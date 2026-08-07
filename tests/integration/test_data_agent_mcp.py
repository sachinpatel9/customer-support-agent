"""
Integration tests for the not-yet-built `src/agents/data_agent.py` (Module 1),
run against the REAL local MCP server AND the REAL OpenAI API (default
`openai/gpt-4o` via ADK's `LiteLlm`), reusing the exact pattern proven in
notebooks/test_mcp_server.ipynb (the cells defining `customer_agent` /
`ask_agent_capture`).

Unlike tests/unit/test_data_agent.py (scripted FakeLlm, no network calls to
an LLM), every agent here is built via `build_data_agent(mcp_server_url,
tracer)` with NO `model=` override, so it falls back to its default
LiteLlm("openai/gpt-4o") -- proving the model itself picks the right tool
and (scenario 2) actually honors the re-fetch-after-write instruction on its
own, not just in a scripted unit test.

Requires OPENAI_API_KEY (loaded from a gitignored .env at the repo root by
tests/integration/conftest.py). The whole module is skipped if that key
isn't set. These are real, metered API calls -- kept to 3 focused scenarios
by design. They can be flaky/slow (real network, real model); each scenario
retries the LLM call via agents.mcp_support.with_rate_limit_retry /
is_rate_limit_error on a detected rate-limit error before giving up -- retry
rather than assuming a failure means a real bug, the free/low tier can be
tight.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import mcp_support
from agents.data_agent import build_data_agent
from agents.mcp_support import with_rate_limit_retry
from agents.tracing import ToolCallTracer

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY"
)


# ---------------------------------------------------------------------------
# Test harness: drive a mode='single_turn' agent, real model end to end
# ---------------------------------------------------------------------------

def _payload(record: dict) -> dict:
    """Decode the JSON payload the real MCP server embedded in a tracer
    record's raw `result` dict, reusing mcp_support.parse_tool_payload
    (which expects an object exposing `.response`, so wrap the raw dict)."""
    return mcp_support.parse_tool_payload(SimpleNamespace(response=record["result"]))


def _digits(value) -> str:
    return "".join(ch for ch in str(value) if ch.isdigit())


async def _ask(agent: LlmAgent, question: str):
    """Send `question` to `agent` (mode='single_turn') through a throwaway
    chat-mode parent that always delegates -- the shape Module 2's real
    coordinator will use. The parent also runs the real default model, so
    its decision to delegate is genuine rather than scripted, matching the
    notebook's ask_agent_capture harness. Returns the list of ADK events.
    """
    parent = LlmAgent(
        name="test_harness_parent",
        model=LiteLlm(model="openai/gpt-4o"),
        mode="chat",
        sub_agents=[agent],
        instruction=(
            "You are a coordinator. For any customer data question or "
            "request, delegate it to the customer_data_agent sub-agent "
            "verbatim and return its answer."
        ),
    )
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="integration_harness", user_id="test_user", session_id="test_session"
    )
    runner = Runner(agent=parent, session_service=session_service, app_name="integration_harness")
    content = types.Content(role="user", parts=[types.Part(text=question)])
    return list(
        runner.run(user_id="test_user", session_id="test_session", new_message=content)
    )


# ---------------------------------------------------------------------------
# 1. Read: real model picks get_customer, returns correct data
# ---------------------------------------------------------------------------

class TestRealModelReadsCustomer:
    async def test_get_details_for_customer_3(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer)

        await with_rate_limit_retry(_ask, agent, "What are the details for customer 3?")

        tool_names = [r["tool_name"] for r in tracer.get_records()]
        assert "get_customer" in tool_names

        get_records = [r for r in tracer.get_records() if r["tool_name"] == "get_customer"]
        payload = _payload(get_records[-1])
        assert payload["success"] is True
        assert payload["customer"]["id"] == 3
        assert payload["customer"]["name"] == "Carol White"
        assert payload["customer"]["email"] == "carol.white@email.com"


# ---------------------------------------------------------------------------
# 2. Write + verify: real model updates, then re-fetches per its instruction
# ---------------------------------------------------------------------------

class TestRealModelUpdatesAndVerifiesCustomer:
    async def test_update_phone_then_confirm(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer)

        await with_rate_limit_retry(
            _ask,
            agent,
            "Update customer 3's phone number to 312-555-0198 and confirm the change",
        )

        tool_names = [r["tool_name"] for r in tracer.get_records()]
        assert "update_customer" in tool_names
        assert "get_customer" in tool_names
        # Proves the instruction's re-fetch-after-write ordering, not just
        # that both tools happened to be called at some point.
        assert tool_names.index("update_customer") < tool_names.index("get_customer")

        get_records = [r for r in tracer.get_records() if r["tool_name"] == "get_customer"]
        final_payload = _payload(get_records[-1])
        assert final_payload["success"] is True
        assert final_payload["customer"]["id"] == 3
        assert _digits(final_payload["customer"]["phone"]) == "3125550198"

        # Independent verification, bypassing the agent entirely.
        raw = mcp_support.raw_mcp_call(
            mcp_server_url,
            "tools/call",
            {"name": "get_customer", "arguments": {"customer_id": 3}},
        )
        raw_payload = json.loads(raw["result"]["content"][0]["text"])
        assert _digits(raw_payload["customer"]["phone"]) == "3125550198"


# ---------------------------------------------------------------------------
# 3. Disable + verify: real model disables, ideally re-confirms via get
# ---------------------------------------------------------------------------

class TestRealModelDisablesCustomer:
    async def test_disable_customer_4(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer)

        await with_rate_limit_retry(_ask, agent, "Disable customer 4")

        tool_names = [r["tool_name"] for r in tracer.get_records()]
        assert "disable_customer" in tool_names
        assert "get_customer" in tool_names, (
            "expected a confirming get_customer per the "
            "re-fetch-after-write instruction"
        )

        # Independent verification, bypassing the agent entirely.
        raw = mcp_support.raw_mcp_call(
            mcp_server_url,
            "tools/call",
            {"name": "get_customer", "arguments": {"customer_id": 4}},
        )
        raw_payload = json.loads(raw["result"]["content"][0]["text"])
        assert raw_payload["success"] is True
        assert raw_payload["customer"]["status"] == "disabled"
