"""
Tests for the not-yet-built `src/agents/mcp_support.py` (Module 0).

Contract under test (finalized by the Validation Agent, implemented next by
the Build Agent):

    parse_tool_payload(function_response) -> dict
        `function_response` is any object exposing a `.response` attribute
        (matches google.genai.types.FunctionResponse, as returned by ADK's
        `event.get_function_responses()`). Mirrors the notebook's reference
        implementation (notebooks/test_mcp_server.ipynb, cell 9):
          - raw = function_response.response
          - if raw is not a dict -> {}
          - if raw has no "content" key but has an "error" key ->
                {"success": False, "error": raw["error"]}
          - else scan raw["content"] for the first {"type": "text", ...} part
            and json.loads() its "text"; on JSON decode failure, fall back to
            {"success": False, "error": <raw text>}
          - if nothing matched -> {}

    raw_mcp_call(server_url: str, method: str, params: dict, request_id: int = 999) -> dict
        POSTs a JSON-RPC 2.0 envelope to `server_url` (e.g.
        "http://127.0.0.1:PORT/mcp"), strips a leading "data:" SSE prefix from
        the response body, json.loads()s the remainder, and returns the parsed
        dict. Tested here against a REAL local instance of src/mcp_server.py
        (see tests/conftest.py::mcp_server_url).

    is_rate_limit_error(exc: Exception) -> bool
        True if any of the markers ("RESOURCE_EXHAUSTED", "RATE_LIMIT",
        "RateLimitError", "429") appears verbatim (case-sensitive substring)
        in str(exc) OR in type(exc).__name__. Pure function.

    parse_retry_delay(exc: Exception, default: float = 30.0) -> float
        Regex-extracts a "retry in X.Ys" (or "Xs") delay from str(exc);
        returns `default` if no match.

    async def with_rate_limit_retry(async_fn, *args, max_retries: int = 4, **kwargs)
        Calls `async_fn(*args, **kwargs)`. On an exception for which
        is_rate_limit_error() is True, sleeps parse_retry_delay(exc) seconds
        (via asyncio.sleep) and retries, up to max_retries attempts, then
        re-raises the last exception. Non-rate-limit exceptions propagate
        immediately without sleeping/retrying.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from agents import mcp_support


# ---------------------------------------------------------------------------
# parse_tool_payload
# ---------------------------------------------------------------------------

class TestParseToolPayload:
    def test_success_shape_content_text_json(self):
        from google.genai import types

        payload = {"success": True, "customer": {"id": 1, "name": "Alice Johnson"}}
        fr = types.FunctionResponse(
            name="get_customer",
            response={"content": [{"type": "text", "text": json.dumps(payload)}]},
        )
        assert mcp_support.parse_tool_payload(fr) == payload

    def test_bare_error_shape(self):
        from google.genai import types

        fr = types.FunctionResponse(name="get_customer", response={"error": "boom"})
        assert mcp_support.parse_tool_payload(fr) == {"success": False, "error": "boom"}

    def test_content_text_not_valid_json_falls_back_to_error(self):
        from google.genai import types

        fr = types.FunctionResponse(
            name="get_customer",
            response={"content": [{"type": "text", "text": "not json at all"}]},
        )
        result = mcp_support.parse_tool_payload(fr)
        assert result == {"success": False, "error": "not json at all"}

    def test_empty_response_dict_returns_empty_dict(self):
        from google.genai import types

        fr = types.FunctionResponse(name="get_customer", response={})
        assert mcp_support.parse_tool_payload(fr) == {}

    def test_response_none_returns_empty_dict(self):
        from google.genai import types

        fr = types.FunctionResponse(name="get_customer", response=None)
        assert mcp_support.parse_tool_payload(fr) == {}

    def test_content_with_no_text_parts_returns_empty_dict(self):
        from google.genai import types

        fr = types.FunctionResponse(
            name="get_customer",
            response={"content": [{"type": "image", "data": "..."}]},
        )
        assert mcp_support.parse_tool_payload(fr) == {}

    def test_accepts_any_duck_typed_object_with_response_attribute(self):
        # Doesn't have to be a real google.genai.types.FunctionResponse --
        # anything with a `.response` dict attribute must work.
        payload = {"success": True, "count": 2}
        fake = SimpleNamespace(
            response={"content": [{"type": "text", "text": json.dumps(payload)}]}
        )
        assert mcp_support.parse_tool_payload(fake) == payload


# ---------------------------------------------------------------------------
# raw_mcp_call -- against a REAL running src/mcp_server.py instance
# ---------------------------------------------------------------------------

class TestRawMcpCall:
    def test_tools_list_returns_all_six_customer_tools(self, mcp_server_url):
        response = mcp_support.raw_mcp_call(mcp_server_url, "tools/list", {})
        assert response["jsonrpc"] == "2.0"
        tool_names = {t["name"] for t in response["result"]["tools"]}
        assert tool_names == {
            "get_customer",
            "list_customers",
            "add_customer",
            "update_customer",
            "disable_customer",
            "activate_customer",
        }

    def test_tools_call_get_customer_existing_id(self, mcp_server_url):
        response = mcp_support.raw_mcp_call(
            mcp_server_url, "tools/call", {"name": "get_customer", "arguments": {"customer_id": 1}}
        )
        assert "result" in response, response
        text = response["result"]["content"][0]["text"]
        payload = json.loads(text)
        assert payload["success"] is True
        assert payload["customer"]["id"] == 1

    def test_tools_call_get_customer_nonexistent_id(self, mcp_server_url):
        response = mcp_support.raw_mcp_call(
            mcp_server_url, "tools/call", {"name": "get_customer", "arguments": {"customer_id": 999999}}
        )
        assert "result" in response, response
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["success"] is False
        assert "not found" in payload["error"].lower()

    def test_request_id_round_trips(self, mcp_server_url):
        response = mcp_support.raw_mcp_call(mcp_server_url, "tools/list", {}, request_id=4242)
        assert response["id"] == 4242

    def test_default_request_id_is_999(self, mcp_server_url):
        response = mcp_support.raw_mcp_call(mcp_server_url, "tools/list", {})
        assert response["id"] == 999


# ---------------------------------------------------------------------------
# is_rate_limit_error
# ---------------------------------------------------------------------------

class TestIsRateLimitError:
    def test_true_for_resource_exhausted_marker_in_message(self):
        exc = Exception("google.api_core.exceptions.ResourceExhausted: 429 RESOURCE_EXHAUSTED")
        assert mcp_support.is_rate_limit_error(exc) is True

    def test_true_for_429_marker_in_message(self):
        exc = Exception("HTTP error: 429 Too Many Requests")
        assert mcp_support.is_rate_limit_error(exc) is True

    def test_true_for_rate_limit_marker_in_message(self):
        exc = Exception("Provider returned RATE_LIMIT_EXCEEDED")
        assert mcp_support.is_rate_limit_error(exc) is True

    def test_true_when_marker_only_in_exception_type_name(self):
        class RateLimitError(Exception):
            pass

        exc = RateLimitError("please slow down")
        assert mcp_support.is_rate_limit_error(exc) is True

    def test_false_for_unrelated_exception(self):
        exc = ValueError("customer name is required")
        assert mcp_support.is_rate_limit_error(exc) is False

    def test_false_for_case_mismatched_marker(self):
        # Markers are matched case-sensitively against str(exc)/type name,
        # same as the notebook's reference implementation -- this pins that
        # behavior rather than silently becoming case-insensitive.
        exc = Exception("rate limit exceeded, please slow down")
        assert mcp_support.is_rate_limit_error(exc) is False


# ---------------------------------------------------------------------------
# parse_retry_delay
# ---------------------------------------------------------------------------

class TestParseRetryDelay:
    def test_parses_decimal_seconds(self):
        exc = Exception("Quota exceeded, retry in 12.5s")
        assert mcp_support.parse_retry_delay(exc) == 12.5

    def test_parses_integer_seconds(self):
        exc = Exception("Quota exceeded, retry in 7s")
        assert mcp_support.parse_retry_delay(exc) == 7.0

    def test_falls_back_to_default_when_no_pattern_present(self):
        exc = Exception("Some unrelated error message")
        assert mcp_support.parse_retry_delay(exc) == 30.0

    def test_falls_back_to_custom_default(self):
        exc = Exception("Some unrelated error message")
        assert mcp_support.parse_retry_delay(exc, default=5.0) == 5.0


# ---------------------------------------------------------------------------
# with_rate_limit_retry
# ---------------------------------------------------------------------------

class _RateLimitError(Exception):
    pass


def _scripted_async_fn(effects):
    """Returns an async fn that pops the next effect on each call.

    An effect that is an Exception instance is raised; anything else is
    returned. Records call count and the args/kwargs it was invoked with.
    """
    state = {"calls": 0, "call_args": []}

    async def _fn(*args, **kwargs):
        idx = state["calls"]
        state["calls"] += 1
        state["call_args"].append((args, kwargs))
        effect = effects[idx]
        if isinstance(effect, BaseException):
            raise effect
        return effect

    _fn.state = state
    return _fn


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    """Prevent any test in this module from actually sleeping."""
    calls = []

    async def _fake_sleep(seconds):
        calls.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    return calls


class TestWithRateLimitRetry:
    async def test_success_on_first_try_does_not_sleep(self, _no_real_sleep):
        fn = _scripted_async_fn(["ok"])
        result = await mcp_support.with_rate_limit_retry(fn)
        assert result == "ok"
        assert fn.state["calls"] == 1
        assert _no_real_sleep == []

    async def test_passes_through_args_and_kwargs(self, _no_real_sleep):
        fn = _scripted_async_fn(["ok"])
        result = await mcp_support.with_rate_limit_retry(fn, "a", b=2)
        assert result == "ok"
        assert fn.state["call_args"] == [(("a",), {"b": 2})]

    async def test_success_after_n_retries(self, _no_real_sleep):
        fn = _scripted_async_fn(
            [_RateLimitError("429 retry in 1s"), _RateLimitError("429 retry in 1s"), "ok"]
        )
        result = await mcp_support.with_rate_limit_retry(fn, max_retries=4)
        assert result == "ok"
        assert fn.state["calls"] == 3
        assert len(_no_real_sleep) == 2

    async def test_exhausting_retries_reraises_last_exception(self, _no_real_sleep):
        err = _RateLimitError("429 RESOURCE_EXHAUSTED")
        fn = _scripted_async_fn([err, err, err])
        with pytest.raises(_RateLimitError):
            await mcp_support.with_rate_limit_retry(fn, max_retries=2)
        # initial attempt + 2 retries = 3 calls
        assert fn.state["calls"] == 3
        assert len(_no_real_sleep) == 2

    async def test_non_rate_limit_exception_propagates_immediately(self, _no_real_sleep):
        fn = _scripted_async_fn([ValueError("not a rate limit issue")])
        with pytest.raises(ValueError):
            await mcp_support.with_rate_limit_retry(fn, max_retries=4)
        assert fn.state["calls"] == 1
        assert _no_real_sleep == []
