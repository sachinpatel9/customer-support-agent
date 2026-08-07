"""
End-to-end system tests for the not-yet-built `src/customer_support/agent.py`
(Module 3) -- the `adk web`-deployable package that wires together the real
Module 1 Data Agent and Module 2 Coordinator via `build_root_agent`.

Run against the REAL local MCP server (session-scoped `mcp_server_url`
fixture) AND the REAL OpenAI API (default `openai/gpt-4o` via ADK's
`LiteLlm` -- no `model=` override anywhere below), so the model itself must
decide how to interpret each request, whether/how to delegate to
customer_data_agent, and which MCP tools to call and in what order. Mirrors
tests/integration/test_coordinator_delegation.py's philosophy, one level up
the stack (the full assembled package, not just the Coordinator + a
hand-built Data Agent).

Requires OPENAI_API_KEY (loaded from a gitignored .env at the repo root by
tests/system/conftest.py). The whole module is skipped if that key isn't
set.

Contract under test (`src/customer_support/agent.py`):

    build_root_agent(mcp_server_url: str, tracer=None) -> LlmAgent
        Builds a fresh `customer_data_agent` (via `build_data_agent`) and a
        fresh `customer_support_coordinator` (via `build_coordinator_agent`)
        wired together against `mcp_server_url`, sharing one `tracer` (a
        fresh `ToolCallTracer()` is created internally when `tracer=None`).
        Returns the coordinator -- the root, chat-mode agent. Each scenario
        below builds its OWN root_agent + tracer so tool-call evidence never
        bleeds between scenarios.

Tracer ordering fact (established in Module 2): `after_tool_callback` fires
on tool COMPLETION, and each Coordinator -> `customer_data_agent` call wraps
the wrapped Data Agent's entire turn for that call. So for any delegated
request, the shared tracer ends up with blocks of records tagged
`agent_name="customer_data_agent"` (the Data Agent's real MCP tool calls,
in call order) each followed by one record tagged
`agent_name="customer_support_coordinator"` (the Coordinator's own outer
call INTO the `customer_data_agent` tool for that block) -- never
interleaved, and never the reverse order within a block. Every assertion
below filters by `agent_name` first, rather than reading the tracer
top-down as if it mirrored the architecture diagram.

One more real-model wrinkle observed while verifying these tests against a
throwaway stub implementation: for a multi-clause request (e.g. "update X
... and show the updated record"), the real Coordinator sometimes issues
TWO separate `customer_data_agent` delegate calls in the same turn (e.g. one
to perform the write, a second explicitly to (re)fetch and present the
record) rather than one -- both legitimate decompositions of the same user
ask. So assertions below check that there is AT LEAST ONE
`customer_support_coordinator`-tagged record and that EVERY one of them is
named `customer_data_agent` (the Coordinator never calls any other tool),
rather than pinning an exact count.

Results table: every scenario records exactly one row (pass or fail) into
the shared `results_collector` fixture (tests/system/conftest.py) inside a
try/except around its assertions, so `tests/system/TEST_RESULTS.md` always
ends up with all 5 rows -- one test failing never stops the others from
running or from being recorded.
"""

import os
from types import SimpleNamespace

import pytest

from agents import mcp_support
from agents.mcp_support import with_rate_limit_retry
from agents.tracing import ToolCallTracer
from customer_support.agent import build_root_agent
from tests.harness import run_agent

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY"
)


def _payload(record: dict) -> dict:
    """Decode the JSON payload the real MCP server embedded in a tracer
    record's raw `result` dict, reusing mcp_support.parse_tool_payload
    (which expects an object exposing `.response`, so wrap the raw dict)."""
    return mcp_support.parse_tool_payload(SimpleNamespace(response=record["result"]))


def _data_records(tracer: ToolCallTracer) -> list:
    """Records for the real MCP tool calls the wrapped Data Agent made,
    tagged with its own agent_name -- NOT the Coordinator's outer handoff
    record (see module docstring's ordering note)."""
    return [r for r in tracer.get_records() if r["agent_name"] == "customer_data_agent"]


def _coordinator_records(tracer: ToolCallTracer) -> list:
    """Records for the Coordinator's own tool call(s) -- i.e. its handoff
    INTO the auto-exposed customer_data_agent tool."""
    return [
        r for r in tracer.get_records() if r["agent_name"] == "customer_support_coordinator"
    ]


# ---------------------------------------------------------------------------
# 1. Lookup + summarize
# ---------------------------------------------------------------------------

class TestLookupAndSummarize:
    async def test_find_customer_3_and_summarize(self, mcp_server_url, results_collector):
        request_text = "Find customer ID 3 and summarize their account information."
        expected = (
            "Delegates to customer_data_agent; Data Agent calls get_customer"
            "(customer_id=3); final summary includes Carol White's name and email."
        )
        tracer = ToolCallTracer()
        root_agent = build_root_agent(mcp_server_url=mcp_server_url, tracer=tracer)

        try:
            final_text = await with_rate_limit_retry(run_agent, root_agent, request_text)

            data_records = _data_records(tracer)
            data_tool_names = [r["tool_name"] for r in data_records]
            assert "get_customer" in data_tool_names

            get_records = [r for r in data_records if r["tool_name"] == "get_customer"]
            payload = _payload(get_records[-1])
            assert payload["success"] is True
            assert payload["customer"]["id"] == 3
            assert payload["customer"]["name"] == "Carol White"

            coordinator_records = _coordinator_records(tracer)
            assert len(coordinator_records) >= 1
            assert all(r["tool_name"] == "customer_data_agent" for r in coordinator_records)

            lower_text = final_text.lower()
            assert "carol" in lower_text
            assert payload["customer"]["email"].lower() in lower_text

            actual = (
                f"get_customer(customer_id=3) -> {payload['customer']['name']}, "
                f"{payload['customer']['email']}; summary confirmed in final text."
            )
        except AssertionError as exc:
            results_collector.record(request_text, expected, f"FAILED: {exc}", False)
            raise
        else:
            results_collector.record(request_text, expected, actual, True)


# ---------------------------------------------------------------------------
# 2. Add + verify (vague prompt, model invents the details)
# ---------------------------------------------------------------------------

class TestAddAndVerify:
    async def test_add_new_customer_and_confirm_created(self, mcp_server_url, results_collector):
        # No name/email/phone specified on purpose -- this is the test of the
        # verify-after-write instruction under a vague, LLM-must-invent-the-
        # details prompt. We explicitly authorize inventing placeholder
        # details (rather than leaving the request fully silent on that
        # point) because a verification run against a real stub showed
        # gpt-4o otherwise reasonably choosing to ask the user for a name
        # instead of delegating at all -- a legitimate assistant behavior,
        # just not the one this scenario is designed to exercise. The
        # invented name/email are still never hardcoded/asserted verbatim
        # below; only their structural consistency across add_customer ->
        # get_customer is checked.
        request_text = (
            "Add a new customer and confirm that the record was created. "
            "No specific details were provided, so use reasonable placeholder "
            "values for the required fields."
        )
        expected = (
            "Delegates to customer_data_agent; Data Agent calls add_customer then "
            "get_customer (verify-after-write) for the newly created id."
        )
        tracer = ToolCallTracer()
        root_agent = build_root_agent(mcp_server_url=mcp_server_url, tracer=tracer)

        try:
            final_text = await with_rate_limit_retry(run_agent, root_agent, request_text)

            data_records = _data_records(tracer)
            data_tool_names = [r["tool_name"] for r in data_records]
            assert "add_customer" in data_tool_names
            assert "get_customer" in data_tool_names

            add_index = data_tool_names.index("add_customer")
            # verify-after-write: the very next data_agent record must be the
            # get_customer re-fetch confirming it landed.
            assert data_tool_names[add_index + 1] == "get_customer"

            add_payload = _payload(data_records[add_index])
            assert add_payload["success"] is True
            new_id = add_payload["customer"]["id"]

            verify_record = data_records[add_index + 1]
            assert verify_record["args"].get("customer_id") == new_id

            verify_payload = _payload(verify_record)
            assert verify_payload["success"] is True
            assert verify_payload["customer"]["id"] == new_id
            assert verify_payload["customer"]["name"] == add_payload["customer"]["name"]
            assert verify_payload["customer"]["email"] == add_payload["customer"]["email"]

            coordinator_records = _coordinator_records(tracer)
            assert len(coordinator_records) >= 1
            assert all(r["tool_name"] == "customer_data_agent" for r in coordinator_records)

            assert final_text.strip() != ""

            actual = (
                f"add_customer -> id={new_id} ({add_payload['customer']['name']}); "
                f"get_customer(customer_id={new_id}) confirmed matching name/email."
            )
        except AssertionError as exc:
            results_collector.record(request_text, expected, f"FAILED: {exc}", False)
            raise
        else:
            results_collector.record(request_text, expected, actual, True)


# ---------------------------------------------------------------------------
# 3. Update email + verify
# ---------------------------------------------------------------------------

class TestUpdateEmailAndVerify:
    async def test_update_customer_2_email_and_confirm(self, mcp_server_url, results_collector):
        target_email = "bob.smith.updated@example.com"
        request_text = (
            "Update the email address of customer ID 2 to "
            f"{target_email} and show the updated record."
        )
        expected = (
            "Delegates to customer_data_agent; update_customer(id=2, "
            f"email={target_email}) then get_customer(id=2) confirming that "
            "exact email."
        )
        tracer = ToolCallTracer()
        root_agent = build_root_agent(mcp_server_url=mcp_server_url, tracer=tracer)

        try:
            final_text = await with_rate_limit_retry(run_agent, root_agent, request_text)

            data_records = _data_records(tracer)
            data_tool_names = [r["tool_name"] for r in data_records]
            assert "update_customer" in data_tool_names
            assert "get_customer" in data_tool_names

            update_index = data_tool_names.index("update_customer")
            assert data_tool_names[update_index + 1] == "get_customer"

            update_record = data_records[update_index]
            assert update_record["args"].get("customer_id") == 2
            assert update_record["args"].get("email") == target_email

            update_payload = _payload(update_record)
            assert update_payload["success"] is True
            assert update_payload["customer"]["email"] == target_email

            verify_record = data_records[update_index + 1]
            assert verify_record["args"].get("customer_id") == 2

            verify_payload = _payload(verify_record)
            assert verify_payload["success"] is True
            assert verify_payload["customer"]["id"] == 2
            assert verify_payload["customer"]["email"] == target_email

            coordinator_records = _coordinator_records(tracer)
            assert len(coordinator_records) >= 1
            assert all(r["tool_name"] == "customer_data_agent" for r in coordinator_records)

            assert target_email.lower() in final_text.lower()

            actual = (
                f"update_customer(id=2, email={target_email}) -> "
                f"get_customer(id=2) confirmed email={target_email}."
            )
        except AssertionError as exc:
            results_collector.record(request_text, expected, f"FAILED: {exc}", False)
            raise
        else:
            results_collector.record(request_text, expected, actual, True)


# ---------------------------------------------------------------------------
# 4. Disable + verify
# ---------------------------------------------------------------------------

class TestDisableAndVerify:
    async def test_disable_customer_4_and_confirm_status(self, mcp_server_url, results_collector):
        request_text = "Disable customer ID 4 and confirm the new status."
        expected = (
            "Delegates to customer_data_agent; disable_customer(id=4) then "
            "get_customer(id=4) confirming status == 'disabled'."
        )
        tracer = ToolCallTracer()
        root_agent = build_root_agent(mcp_server_url=mcp_server_url, tracer=tracer)

        try:
            final_text = await with_rate_limit_retry(run_agent, root_agent, request_text)

            data_records = _data_records(tracer)
            data_tool_names = [r["tool_name"] for r in data_records]
            assert "disable_customer" in data_tool_names
            assert "get_customer" in data_tool_names

            disable_index = data_tool_names.index("disable_customer")
            assert data_tool_names[disable_index + 1] == "get_customer"

            disable_record = data_records[disable_index]
            assert disable_record["args"].get("customer_id") == 4

            disable_payload = _payload(disable_record)
            assert disable_payload["success"] is True
            assert disable_payload["customer"]["status"] == "disabled"

            verify_record = data_records[disable_index + 1]
            assert verify_record["args"].get("customer_id") == 4

            verify_payload = _payload(verify_record)
            assert verify_payload["success"] is True
            assert verify_payload["customer"]["id"] == 4
            assert verify_payload["customer"]["status"] == "disabled"

            coordinator_records = _coordinator_records(tracer)
            assert len(coordinator_records) >= 1
            assert all(r["tool_name"] == "customer_data_agent" for r in coordinator_records)

            assert "disabl" in final_text.lower()

            actual = (
                "disable_customer(id=4) -> get_customer(id=4) confirmed "
                "status=disabled."
            )
        except AssertionError as exc:
            results_collector.record(request_text, expected, f"FAILED: {exc}", False)
            raise
        else:
            results_collector.record(request_text, expected, actual, True)


# ---------------------------------------------------------------------------
# 5. Multi-step: lookup, update, confirm
# ---------------------------------------------------------------------------

class TestMultiStepLookupUpdateConfirm:
    async def test_find_update_phone_and_confirm(self, mcp_server_url, results_collector):
        new_phone = "312-555-0198"
        request_text = (
            "Find customer ID 3, update the phone number to "
            f"{new_phone}, and confirm the change."
        )
        expected = (
            "Data Agent sequence get_customer -> update_customer -> "
            "get_customer (all tagged customer_data_agent), followed by "
            "exactly one customer_data_agent-named record tagged "
            "customer_support_coordinator."
        )
        tracer = ToolCallTracer()
        root_agent = build_root_agent(mcp_server_url=mcp_server_url, tracer=tracer)

        try:
            final_text = await with_rate_limit_retry(run_agent, root_agent, request_text)

            data_records = _data_records(tracer)
            data_tool_names = [r["tool_name"] for r in data_records]
            assert data_tool_names == ["get_customer", "update_customer", "get_customer"]

            for record in data_records:
                assert record["args"].get("customer_id") == 3

            final_get_payload = _payload(data_records[-1])
            assert final_get_payload["success"] is True
            assert final_get_payload["customer"]["id"] == 3
            assert final_get_payload["customer"]["phone"] == new_phone

            coordinator_records = _coordinator_records(tracer)
            assert len(coordinator_records) >= 1
            assert all(r["tool_name"] == "customer_data_agent" for r in coordinator_records)

            assert new_phone in final_text

            actual = (
                "get_customer -> update_customer -> get_customer; phone "
                f"confirmed as {new_phone}."
            )
        except AssertionError as exc:
            results_collector.record(request_text, expected, f"FAILED: {exc}", False)
            raise
        else:
            results_collector.record(request_text, expected, actual, True)
