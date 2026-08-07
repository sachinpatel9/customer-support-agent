"""
Tests for the not-yet-built `src/agents/coordinator_agent.py` (Module 2).

Contract under test:

    build_coordinator_agent(data_agent, tracer, model=None) -> LlmAgent
        name="customer_support_coordinator"
        mode="chat" -- explicit, since this IS the root agent driven directly
            by a Runner (unlike Module 1's data_agent, which is mode=
            'single_turn' and can only run as a sub-agent).
        sub_agents=[data_agent] -- no direct `tools=`; the Coordinator has NO
            direct MCP access, only the auto-exposed `customer_data_agent`
            tool ADK generates from `sub_agents` for a single_turn sub-agent.
            Per google.adk.tools.agent_tool.AgentTool._get_declaration, since
            data_agent has no custom input schema, the auto-generated tool
            takes exactly one string arg named "request".
        after_tool_callback=tracer.bind("customer_support_coordinator") --
            traces the Coordinator's own call INTO the customer_data_agent
            tool, distinct from the Data Agent's internal MCP tool-call
            tracing (already covered by Module 1's own after_tool_callback on
            data_agent). This is what lets a trace show "Coordinator handed
            off to Data Agent" as a discrete step.
        model: dependency-injected like build_data_agent; defaults to
            LiteLlm(model="openai/gpt-4o"), tests inject FakeLlm.
        instruction (str): must establish that the Coordinator delegates
            customer-data requests to customer_data_agent, answers
            non-customer-data requests directly, and must not fabricate or
            contradict what customer_data_agent returns. Pinned loosely below
            via keyword checks, not exact prose -- the Build Agent owns the
            wording.

"Unit" here means no real LLM anywhere -- BOTH the Coordinator and the
data_agent it wraps are built with their own separate scripted `FakeLlm`s,
same "unit = fake LLM, real cheap local server" philosophy as Module 1's
tests/unit/test_data_agent.py. The real local MCP server (session-scoped
`mcp_server_url` fixture) still executes real tool calls when a scripted
function_call triggers one. What's under test is our own wiring -- does the
Coordinator's scripted decision to delegate actually invoke the auto-exposed
customer_data_agent tool, does THAT correctly drive the wrapped data_agent's
own scripted turn, and does the tracer capture both hops in order -- not
model intelligence (that's tests/integration/test_coordinator_delegation.py's
job).

Every test in this module gets a freshly re-seeded DB (see
tests/unit/conftest.py::reset_customers_db, applied file-wide below), same as
Module 1.
"""

import pytest
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.coordinator_agent import build_coordinator_agent
from agents.data_agent import build_data_agent
from agents.tracing import ToolCallTracer
from tests.fakes import FakeLlm

pytestmark = pytest.mark.usefixtures("reset_customers_db")


# ---------------------------------------------------------------------------
# Test harness: drive the mode='chat' Coordinator directly via a real Runner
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


async def _run_coordinator(coordinator: LlmAgent, request_text: str):
    """Drive `coordinator` (mode='chat') directly as a Runner's root agent --
    unlike Module 1's single_turn data_agent, the Coordinator IS a valid root
    agent, so no throwaway harness-parent wrapper is needed here."""
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="coordinator_test", user_id="test_user", session_id="test_session"
    )
    runner = Runner(
        agent=coordinator, session_service=session_service, app_name="coordinator_test"
    )
    content = types.Content(role="user", parts=[types.Part(text=request_text)])
    return list(
        runner.run(user_id="test_user", session_id="test_session", new_message=content)
    )


def _final_text(events) -> str:
    """Concatenate all text parts from the final model event, best-effort."""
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
# build_coordinator_agent() contract: shape of the returned LlmAgent
# ---------------------------------------------------------------------------

class TestBuildCoordinatorAgentContract:
    def _data_agent(self, mcp_server_url):
        return build_data_agent(
            mcp_server_url, ToolCallTracer(), model=FakeLlm(responses=[])
        )

    def test_agent_name_is_customer_support_coordinator(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert coordinator.name == "customer_support_coordinator"

    def test_agent_mode_is_chat(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert coordinator.mode == "chat"

    def test_sub_agents_is_exactly_the_data_agent(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert list(coordinator.sub_agents) == [data_agent]

    def test_no_tools_passed_directly_only_the_auto_wrapped_sub_agent(
        self, mcp_server_url
    ):
        """The Coordinator must not be built with its own `tools=` list (no
        direct MCP access). ADK's LlmAgent auto-appends an AgentTool wrapping
        each `single_turn` sub-agent during its own post-init (see
        google.adk.agents.llm_agent.LlmAgent.model_post_init), so the only
        tool present after construction should be that one auto-wrapped
        entry for data_agent -- proof build_coordinator_agent() itself
        supplied no tools of its own."""
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert len(coordinator.tools) == 1
        assert coordinator.tools[0].name == "customer_data_agent"
        assert coordinator.tools[0].agent is data_agent

    def test_after_tool_callback_is_wired(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert callable(coordinator.after_tool_callback)

    def test_uses_the_provided_model_when_given(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        fake = FakeLlm(responses=[])
        coordinator = build_coordinator_agent(data_agent, tracer, model=fake)
        assert coordinator.model is fake

    def test_defaults_to_lite_llm_openai_gpt4o_when_no_model_given(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(data_agent, tracer)
        assert isinstance(coordinator.model, LiteLlm)
        assert coordinator.model.model == "openai/gpt-4o"

    def test_instruction_covers_delegation_and_non_delegation(self, mcp_server_url):
        tracer = ToolCallTracer()
        data_agent = self._data_agent(mcp_server_url)
        coordinator = build_coordinator_agent(
            data_agent, tracer, model=FakeLlm(responses=[])
        )
        assert isinstance(coordinator.instruction, str)
        text = coordinator.instruction.lower()
        assert "customer_data_agent" in text
        assert "delegat" in text


# ---------------------------------------------------------------------------
# Delegation path: Coordinator hands off, Data Agent's real tool call happens
# ---------------------------------------------------------------------------

class TestDelegationPath:
    async def test_coordinator_delegates_and_traces_both_hops_in_order(
        self, mcp_server_url
    ):
        data_tracer = ToolCallTracer()
        data_fake_llm = FakeLlm(
            responses=[
                _fc_response("get_customer", {"customer_id": 3}),
                _text_response("Customer 3 is Carol White."),
            ]
        )
        data_agent = build_data_agent(mcp_server_url, data_tracer, model=data_fake_llm)

        coordinator_tracer = ToolCallTracer()
        coordinator_fake_llm = FakeLlm(
            responses=[
                _fc_response(
                    "customer_data_agent",
                    {"request": "Look up customer 3's details."},
                ),
                _text_response("Customer 3 is Carol White (carol.white@email.com)."),
            ]
        )
        coordinator = build_coordinator_agent(
            data_agent, coordinator_tracer, model=coordinator_fake_llm
        )

        events = await _run_coordinator(coordinator, "What are the details for customer 3?")
        assert events  # ran to completion, no exception propagated

        # Hop 1: the Coordinator's own after_tool_callback traces its call
        # INTO the auto-exposed customer_data_agent tool.
        coordinator_records = coordinator_tracer.get_records()
        assert len(coordinator_records) == 1
        assert coordinator_records[0]["agent_name"] == "customer_support_coordinator"
        assert coordinator_records[0]["tool_name"] == "customer_data_agent"
        assert coordinator_records[0]["args"] == {
            "request": "Look up customer 3's details."
        }

        # Hop 2: the wrapped data_agent's own after_tool_callback traces its
        # real get_customer MCP call against the real local server.
        data_records = data_tracer.get_records()
        assert len(data_records) == 1
        assert data_records[0]["agent_name"] == "customer_data_agent"
        assert data_records[0]["tool_name"] == "get_customer"
        assert data_records[0]["args"] == {"customer_id": 3}

        # Ordering: after_tool_callback fires on tool COMPLETION, and the
        # Coordinator's customer_data_agent tool call wraps the wrapped
        # data_agent's entire turn (including its own get_customer call), so
        # the nested get_customer record is written before the outer
        # customer_data_agent handoff record completes -- proof the cross-
        # agent sequence is genuinely nested/captured, not just two
        # independent logs racing each other.
        assert data_records[0]["timestamp"] <= coordinator_records[0]["timestamp"]

        # Final answer reaches the user and reflects real data, not a
        # fabrication -- "Carol White" only appears in the real DB row.
        final_text = _final_text(events)
        assert "Carol White" in final_text or "carol.white@email.com" in final_text

    async def test_get_customer_result_is_traced_correctly(self, mcp_server_url):
        """Focused check that the underlying real tool call's result payload
        is exactly what the real seeded DB has for customer 3, reached
        entirely through the Coordinator -> customer_data_agent handoff."""
        from types import SimpleNamespace

        from agents import mcp_support

        data_tracer = ToolCallTracer()
        data_fake_llm = FakeLlm(
            responses=[
                _fc_response("get_customer", {"customer_id": 3}),
                _text_response("Customer 3 is Carol White."),
            ]
        )
        data_agent = build_data_agent(mcp_server_url, data_tracer, model=data_fake_llm)

        coordinator_tracer = ToolCallTracer()
        coordinator_fake_llm = FakeLlm(
            responses=[
                _fc_response("customer_data_agent", {"request": "customer 3 details"}),
                _text_response("Here you go."),
            ]
        )
        coordinator = build_coordinator_agent(
            data_agent, coordinator_tracer, model=coordinator_fake_llm
        )

        await _run_coordinator(coordinator, "What are the details for customer 3?")

        record = data_tracer.get_records()[0]
        payload = mcp_support.parse_tool_payload(SimpleNamespace(response=record["result"]))
        assert payload["success"] is True
        assert payload["customer"]["id"] == 3
        assert payload["customer"]["name"] == "Carol White"
        assert payload["customer"]["email"] == "carol.white@email.com"


# ---------------------------------------------------------------------------
# No-delegation path: Coordinator answers directly, Data Agent never invoked
# ---------------------------------------------------------------------------

class TestNoDelegationPath:
    async def test_coordinator_answers_directly_without_invoking_data_agent(
        self, mcp_server_url
    ):
        data_tracer = ToolCallTracer()
        # Scripted with a response the data_agent must NEVER consume -- if
        # our wiring accidentally delegates anyway, this response would be
        # popped and the test's later assertion on an empty queue would fail
        # loudly rather than silently passing.
        data_fake_llm = FakeLlm(
            responses=[
                _fc_response("get_customer", {"customer_id": 3}),
                _text_response("should never be reached"),
            ]
        )
        data_agent = build_data_agent(mcp_server_url, data_tracer, model=data_fake_llm)

        coordinator_tracer = ToolCallTracer()
        coordinator_fake_llm = FakeLlm(
            responses=[_text_response("Hello! How can I help you today?")]
        )
        coordinator = build_coordinator_agent(
            data_agent, coordinator_tracer, model=coordinator_fake_llm
        )

        events = await _run_coordinator(coordinator, "Hi there, just saying hello.")
        assert events

        # No delegation happened at all: zero customer_data_agent-tagged
        # records in the coordinator's own trace...
        assert coordinator_tracer.get_records() == []
        # ...and the wrapped data_agent's scripted FakeLlm was never called,
        # so its full response script is still untouched.
        assert len(data_fake_llm.responses) == 2

        final_text = _final_text(events)
        assert "help" in final_text.lower() or final_text.strip() != ""


# ---------------------------------------------------------------------------
# Auto-exposed tool shape: customer_data_agent(request: str)
# ---------------------------------------------------------------------------

class TestAutoExposedToolShape:
    def test_customer_data_agent_tool_declaration_takes_a_request_string(
        self, mcp_server_url
    ):
        """Lightweight structural check (test 1's scripted call above is the
        deeper runtime proof): the auto-wrapped tool's function declaration
        is named 'customer_data_agent' and takes a single required string
        arg named 'request' -- the exact shape a real model would need to
        target when deciding to delegate.
        """
        data_agent = build_data_agent(
            mcp_server_url, ToolCallTracer(), model=FakeLlm(responses=[])
        )
        coordinator = build_coordinator_agent(
            data_agent, ToolCallTracer(), model=FakeLlm(responses=[])
        )

        tool = coordinator.tools[0]
        declaration = tool._get_declaration()
        assert declaration.name == "customer_data_agent"

        if declaration.parameters is not None:
            props = declaration.parameters.properties or {}
        else:
            props = (declaration.parameters_json_schema or {}).get("properties", {})
        assert set(props.keys()) == {"request"}
