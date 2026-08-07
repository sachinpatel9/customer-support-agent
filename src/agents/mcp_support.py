"""Shared MCP + rate-limit support helpers (Module 0).

Extracted from the proven notebook reference implementation
(notebooks/test_mcp_server.ipynb, cell 9) and split into small, testable
units. Used by the ADK agents built in later modules.
"""

import asyncio
import json
import re

import requests

# Case-sensitive substring markers that identify a provider rate-limit error.
RATE_LIMIT_MARKERS = ("RESOURCE_EXHAUSTED", "RATE_LIMIT", "RateLimitError", "429")


def parse_tool_payload(function_response):
    """Extract the JSON dict our MCP server embedded in an ADK tool response.

    `function_response` is any object exposing a `.response` attribute (e.g.
    google.genai.types.FunctionResponse). Returns the decoded payload dict,
    a {"success": False, "error": ...} shape for error responses, or {} when
    nothing usable is present.
    """
    raw = function_response.response
    if not isinstance(raw, dict):
        return {}
    if "content" not in raw and "error" in raw:
        return {"success": False, "error": raw["error"]}
    for part in raw.get("content", []) or []:
        if isinstance(part, dict) and part.get("type") == "text":
            try:
                return json.loads(part["text"])
            except (json.JSONDecodeError, TypeError):
                return {"success": False, "error": part.get("text")}
    return {}


def raw_mcp_call(server_url, method, params, request_id=999):
    """POST a JSON-RPC 2.0 request directly to the MCP server and parse it.

    Strips a leading "data:" SSE prefix from the response body before parsing.
    """
    resp = requests.post(
        server_url,
        json={"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
        timeout=10,
    )
    raw = resp.text.strip()
    if raw.startswith("data:"):
        raw = raw[len("data:"):].strip()
    return json.loads(raw)


def is_rate_limit_error(exc):
    """True if `exc` looks like a provider rate-limit / quota error.

    Matches any RATE_LIMIT_MARKERS verbatim (case-sensitive) against str(exc)
    or type(exc).__name__.
    """
    return any(marker in str(exc) for marker in RATE_LIMIT_MARKERS) or any(
        marker in type(exc).__name__ for marker in RATE_LIMIT_MARKERS
    )


def parse_retry_delay(exc, default=30.0):
    """Extract a suggested "retry in X.Ys" delay from str(exc), else `default`."""
    match = re.search(r"retry in ([\d.]+)s", str(exc))
    if match:
        return float(match.group(1))
    return default


async def with_rate_limit_retry(async_fn, *args, max_retries=4, **kwargs):
    """Call `async_fn(*args, **kwargs)`, retrying on rate-limit errors.

    On an exception for which is_rate_limit_error() is True, sleep
    parse_retry_delay(exc) seconds and retry, up to `max_retries` retries
    (i.e. max_retries + 1 total attempts). Non-rate-limit exceptions and the
    final rate-limit exception propagate.
    """
    for attempt in range(max_retries + 1):
        try:
            return await async_fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - deliberate broad catch
            if is_rate_limit_error(exc) and attempt < max_retries:
                await asyncio.sleep(parse_retry_delay(exc))
                continue
            raise
