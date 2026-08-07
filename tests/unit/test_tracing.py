"""
Tests for the not-yet-built `src/agents/tracing.py` (Module 0).

Contract under test:

    class ToolCallTracer:
        def __init__(self): self.records: list[dict] = []

        def bind(self, agent_name: str) -> Callable
            Returns an async callback closure, pre-bound with `agent_name`,
            matching ADK's `LlmAgent.after_tool_callback` signature exactly:
                async def _callback(tool, args, tool_context, tool_response) -> None
            (ADK invokes it as `callback(tool=..., args=..., tool_context=...,
            tool_response=...)` and awaits the result if awaitable -- see
            google/adk/flows/llm_flows/functions.py.) The callback appends one
            record to `self.records` and always returns None (pure observer,
            never overrides the real tool response).

        Each record is a dict with keys:
            "agent_name": str  -- the name bound via bind()
            "tool_name":  str  -- tool.name
            "args":       dict -- the args the tool was called with
            "result":     dict -- the tool_response dict
            "timestamp":  float -- time.time()-style epoch seconds, monotonic
                                    non-decreasing across successive records

        def get_records(self) -> list[dict]
        def reset(self) -> None
        def format_log(self) -> str
            Human-readable, ordered rendering (one line/entry per record)
            containing each record's agent name, tool name, and args/result,
            suitable for printing as evidence.
"""

import asyncio

import pytest
from google.adk.tools.base_tool import BaseTool

from agents.tracing import ToolCallTracer


def _make_tool(name: str) -> BaseTool:
    return BaseTool(name=name, description=f"fake tool {name}")


class TestToolCallTracerBindAndRecord:
    async def test_bound_callback_returns_none_and_does_not_raise(self):
        tracer = ToolCallTracer()
        callback = tracer.bind("coordinator")
        result = await callback(
            tool=_make_tool("get_customer"),
            args={"customer_id": 1},
            tool_context=object(),
            tool_response={"success": True, "customer": {"id": 1}},
        )
        assert result is None

    async def test_records_capture_agent_tool_args_and_result(self):
        tracer = ToolCallTracer()
        callback = tracer.bind("coordinator")
        await callback(
            tool=_make_tool("get_customer"),
            args={"customer_id": 1},
            tool_context=object(),
            tool_response={"success": True, "customer": {"id": 1}},
        )
        records = tracer.get_records()
        assert len(records) == 1
        record = records[0]
        assert record["agent_name"] == "coordinator"
        assert record["tool_name"] == "get_customer"
        assert record["args"] == {"customer_id": 1}
        assert record["result"] == {"success": True, "customer": {"id": 1}}
        assert isinstance(record["timestamp"], float)

    async def test_two_bound_agents_preserve_call_order_in_shared_log(self):
        tracer = ToolCallTracer()
        coordinator_cb = tracer.bind("coordinator")
        specialist_cb = tracer.bind("billing_specialist")

        await coordinator_cb(
            tool=_make_tool("list_customers"),
            args={},
            tool_context=object(),
            tool_response={"success": True, "count": 10, "customers": []},
        )
        await specialist_cb(
            tool=_make_tool("get_customer"),
            args={"customer_id": 3},
            tool_context=object(),
            tool_response={"success": True, "customer": {"id": 3}},
        )
        await coordinator_cb(
            tool=_make_tool("disable_customer"),
            args={"customer_id": 3},
            tool_context=object(),
            tool_response={"success": True, "message": "Customer 3 has been disabled"},
        )

        records = tracer.get_records()
        assert [r["agent_name"] for r in records] == [
            "coordinator",
            "billing_specialist",
            "coordinator",
        ]
        assert [r["tool_name"] for r in records] == [
            "list_customers",
            "get_customer",
            "disable_customer",
        ]
        # order preserved, timestamps non-decreasing
        timestamps = [r["timestamp"] for r in records]
        assert timestamps == sorted(timestamps)

    async def test_multiple_binds_of_same_agent_name_write_to_same_shared_log(self):
        tracer = ToolCallTracer()
        cb_a = tracer.bind("coordinator")
        cb_b = tracer.bind("coordinator")
        await cb_a(tool=_make_tool("get_customer"), args={"customer_id": 1},
                   tool_context=object(), tool_response={"success": True})
        await cb_b(tool=_make_tool("get_customer"), args={"customer_id": 2},
                   tool_context=object(), tool_response={"success": True})
        assert len(tracer.get_records()) == 2


class TestToolCallTracerResetAndFormat:
    async def test_reset_clears_records(self):
        tracer = ToolCallTracer()
        callback = tracer.bind("coordinator")
        await callback(tool=_make_tool("get_customer"), args={"customer_id": 1},
                        tool_context=object(), tool_response={"success": True})
        assert len(tracer.get_records()) == 1
        tracer.reset()
        assert tracer.get_records() == []

    def test_format_log_empty_tracer_is_a_string(self):
        tracer = ToolCallTracer()
        log = tracer.format_log()
        assert isinstance(log, str)

    async def test_format_log_contains_agent_and_tool_names_in_order(self):
        tracer = ToolCallTracer()
        coordinator_cb = tracer.bind("coordinator")
        specialist_cb = tracer.bind("billing_specialist")

        await coordinator_cb(
            tool=_make_tool("list_customers"), args={}, tool_context=object(),
            tool_response={"success": True, "count": 10},
        )
        await specialist_cb(
            tool=_make_tool("get_customer"), args={"customer_id": 3}, tool_context=object(),
            tool_response={"success": True, "customer": {"id": 3}},
        )

        log = tracer.format_log()
        assert log.strip() != ""
        assert "coordinator" in log
        assert "billing_specialist" in log
        assert "list_customers" in log
        assert "get_customer" in log
        # ordered: the first call's tool name appears before the second's
        assert log.index("list_customers") < log.index("get_customer")


class TestToolCallTracerMatchesAfterToolCallbackContract:
    async def test_bound_callback_accepts_keyword_invocation_like_adk_does(self):
        """ADK's LlmAgent invokes canonical after_tool_callbacks as:
            callback(tool=tool, args=function_args, tool_context=tool_context,
                      tool_response=function_response)
        and awaits the result if it's awaitable. Pin that exact call shape.
        """
        tracer = ToolCallTracer()
        callback = tracer.bind("coordinator")
        maybe_awaitable = callback(
            tool=_make_tool("add_customer"),
            args={"name": "New Customer"},
            tool_context=object(),
            tool_response={"success": True, "message": "Customer created with ID 11"},
        )
        if asyncio.iscoroutine(maybe_awaitable) or hasattr(maybe_awaitable, "__await__"):
            result = await maybe_awaitable
        else:
            result = maybe_awaitable
        assert result is None
        assert tracer.get_records()[0]["tool_name"] == "add_customer"
