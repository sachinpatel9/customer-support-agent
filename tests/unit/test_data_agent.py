"""
Tests for the not-yet-built `src/agents/data_agent.py` (Module 1).

Contract under test:

    build_data_agent(mcp_server_url: str, tracer, model=None) -> LlmAgent
        name="customer_data_agent"
        mode='single_turn' -- this agent is meant to be attached to a parent
            coordinator via sub_agents=[...] (Module 2), never run directly
            as a Runner's root agent. ADK enforces this: `LlmAgent as root
            agent must have mode='chat'` is raised if you try, which is why
            every test below drives the agent through a throwaway chat-mode
            parent (see `_drive_single_turn`) instead of handing it straight
            to a Runner -- that parent shape is exactly how Module 2's real
            coordinator will use it.
        tools=[McpToolset(connection_params=StreamableHTTPConnectionParams(
            url=mcp_server_url))]
        after_tool_callback=tracer.bind("customer_data_agent")
        model: uses the caller-supplied `model` verbatim when given (the
            dependency-injection seam FakeLlm relies on below); otherwise
            defaults to LiteLlm(model="openai/gpt-4o").
        instruction (str): must establish that this agent is the only one
            with MCP/database access, that it must pick the right tool for
            the request, and -- load-bearing for later modules -- that after
            any write (add_customer/update_customer/disable_customer/
            activate_customer) it must re-fetch via get_customer to confirm
            the change landed before giving a final answer. Pinned loosely
            below via keyword checks (not exact prose) since the Build Agent
            owns the wording.

"Unit" here means no real LLM (a scripted `FakeLlm` drives every agent
turn) -- NOT no real server. McpToolset needs a live MCP endpoint to
discover tool schemas, so every test below runs against the REAL local
`src/mcp_server.py` via the session-scoped `mcp_server_url` fixture
(tests/conftest.py). What's under test is our own wiring: does a scripted
function_call actually execute against the real tool, get a real result back,
and get recorded correctly by the tracer -- not model intelligence (that's
tests/integration/test_data_agent_mcp.py's job).

Every test in this module gets a freshly re-seeded DB (see
tests/unit/conftest.py::reset_customers_db, applied file-wide below) so
mutations from one test (e.g. the phone-number update) never leak into
another test's assertions.
"""

from types import SimpleNamespace

import pytest
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool import McpToolset
from google.genai import types

from agents import mcp_support
from agents.data_agent import build_data_agent
from agents.tracing import ToolCallTracer
from tests.fakes import FakeLlm

pytestmark = pytest.mark.usefixtures("reset_customers_db")


# ---------------------------------------------------------------------------
# Test harness: drive a mode='single_turn' agent via a throwaway chat parent
# ---------------------------------------------------------------------------

def _fc_response(tool_name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=tool_name, args=args)],
        )
    )


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
    )


async def _drive_single_turn(agent: LlmAgent, request_text: str):
    """Run a mode='single_turn' agent by wrapping it as a sub-agent of a
    throwaway chat-mode parent and sending `request_text` as the user
    message.

    ADK forbids running a single_turn LlmAgent directly as a Runner's root
    agent. The documented pattern (see google.adk.tools.agent_tool.AgentTool's
    docstring) is to attach it via `sub_agents=[...]` on a chat-mode parent,
    which auto-exposes the sub-agent as a callable tool -- this is exactly
    how Module 2's coordinator will use build_data_agent(). The parent's own
    FakeLlm is scripted to emit exactly one function_call targeting the
    sub-agent by name (with the request text as its "request" arg, the shape
    ADK auto-generates for single_turn sub-agent tools), then a closing text
    response.

    Returns the list of ADK events from the run.
    """
    parent_llm = FakeLlm(
        responses=[
            _fc_response(agent.name, {"request": request_text}),
            _text_response("parent done"),
        ]
    )
    parent = LlmAgent(
        name="test_harness_parent",
        model=parent_llm,
        mode="chat",
        sub_agents=[agent],
        instruction="Delegate customer data questions to the sub-agent.",
    )
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="harness", user_id="test_user", session_id="test_session"
    )
    runner = Runner(agent=parent, session_service=session_service, app_name="harness")
    content = types.Content(role="user", parts=[types.Part(text=request_text)])
    return list(runner.run(user_id="test_user", session_id="test_session", new_message=content))


def _payload(record: dict) -> dict:
    """Decode the JSON payload the real MCP server embedded in a tracer
    record's raw `result` dict, reusing mcp_support.parse_tool_payload
    (which expects an object exposing `.response`, so wrap the raw dict)."""
    return mcp_support.parse_tool_payload(SimpleNamespace(response=record["result"]))


# ---------------------------------------------------------------------------
# build_data_agent() contract: shape of the returned LlmAgent
# ---------------------------------------------------------------------------

class TestBuildDataAgentContract:
    def test_agent_name_is_customer_data_agent(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        assert agent.name == "customer_data_agent"

    def test_agent_mode_is_single_turn(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        assert agent.mode == "single_turn"

    def test_agent_has_an_mcp_toolset(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        assert len(agent.tools) == 1
        assert isinstance(agent.tools[0], McpToolset)

    def test_after_tool_callback_is_wired(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        assert callable(agent.after_tool_callback)

    def test_uses_the_provided_model_when_given(self, mcp_server_url):
        tracer = ToolCallTracer()
        fake = FakeLlm(responses=[])
        agent = build_data_agent(mcp_server_url, tracer, model=fake)
        assert agent.model is fake

    def test_defaults_to_lite_llm_openai_gpt4o_when_no_model_given(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer)
        assert isinstance(agent.model, LiteLlm)
        assert agent.model.model == "openai/gpt-4o"

    def test_instruction_declares_sole_mcp_access(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        assert isinstance(agent.instruction, str)
        text = agent.instruction.lower()
        assert "only" in text
        assert "mcp" in text

    def test_instruction_requires_verify_after_write_via_get_customer(self, mcp_server_url):
        tracer = ToolCallTracer()
        agent = build_data_agent(mcp_server_url, tracer, model=FakeLlm(responses=[]))
        text = agent.instruction.lower()
        for write_tool in (
            "add_customer",
            "update_customer",
            "disable_customer",
            "activate_customer",
        ):
            assert write_tool in text, f"instruction must mention {write_tool}"
        assert "get_customer" in text


# ---------------------------------------------------------------------------
# Scripted get_customer: our wiring executes the real tool + traces it
# ---------------------------------------------------------------------------

class TestScriptedGetCustomer:
    async def test_existing_customer_executes_real_tool_and_is_traced(self, mcp_server_url):
        tracer = ToolCallTracer()
        fake_llm = FakeLlm(
            responses=[
                _fc_response("get_customer", {"customer_id": 3}),
                _text_response("Customer 3 is Carol White."),
            ]
        )
        agent = build_data_agent(mcp_server_url, tracer, model=fake_llm)

        await _drive_single_turn(agent, "Get customer 3")

        records = tracer.get_records()
        assert len(records) == 1
        record = records[0]
        assert record["agent_name"] == "customer_data_agent"
        assert record["tool_name"] == "get_customer"
        assert record["args"] == {"customer_id": 3}

        payload = _payload(record)
        assert payload["success"] is True
        assert payload["customer"]["id"] == 3
        assert payload["customer"]["name"] == "Carol White"
        assert payload["customer"]["email"] == "carol.white@email.com"

    async def test_nonexistent_customer_does_not_crash_and_is_still_traced(self, mcp_server_url):
        tracer = ToolCallTracer()
        fake_llm = FakeLlm(
            responses=[
                _fc_response("get_customer", {"customer_id": 999}),
                _text_response("Customer 999 could not be found."),
            ]
        )
        agent = build_data_agent(mcp_server_url, tracer, model=fake_llm)

        events = await _drive_single_turn(agent, "Get customer 999")
        assert events  # ran to completion, no exception propagated

        records = tracer.get_records()
        assert len(records) == 1
        record = records[0]
        assert record["tool_name"] == "get_customer"
        assert record["args"] == {"customer_id": 999}

        payload = _payload(record)
        assert payload["success"] is False
        assert "not found" in payload["error"].lower()


# ---------------------------------------------------------------------------
# Scripted update_customer -> get_customer: verify-after-write, in order
# ---------------------------------------------------------------------------

class TestScriptedUpdateThenVerify:
    async def test_update_then_get_execute_in_order_against_real_server_and_persist(
        self, mcp_server_url
    ):
        tracer = ToolCallTracer()
        new_phone = "+1-312-555-0198"
        fake_llm = FakeLlm(
            responses=[
                _fc_response("update_customer", {"customer_id": 3, "phone": new_phone}),
                _fc_response("get_customer", {"customer_id": 3}),
                _text_response("Phone updated and confirmed."),
            ]
        )
        agent = build_data_agent(mcp_server_url, tracer, model=fake_llm)

        await _drive_single_turn(agent, f"Update customer 3's phone to {new_phone} and confirm")

        records = tracer.get_records()
        assert len(records) == 2
        assert [r["tool_name"] for r in records] == ["update_customer", "get_customer"]
        assert all(r["agent_name"] == "customer_data_agent" for r in records)

        update_payload = _payload(records[0])
        assert update_payload["success"] is True
        assert update_payload["customer"]["phone"] == new_phone

        verify_payload = _payload(records[1])
        assert verify_payload["success"] is True
        assert verify_payload["customer"]["id"] == 3
        assert verify_payload["customer"]["phone"] == new_phone
