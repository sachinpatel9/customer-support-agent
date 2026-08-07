"""Customer Support package root agent (Module 3).

The `adk web`-deployable entry point. It wires together the Module 1
``customer_data_agent`` (the only agent with MCP / database access) and the
Module 2 ``customer_support_coordinator`` (the user-facing, chat-mode root),
sharing a single ``ToolCallTracer`` so every delegated tool call is captured
as ordered evidence.

`adk web` imports the module-level ``root_agent`` defined at the bottom of
this file. It assumes ``src/mcp_server.py`` is ALREADY running separately on
``MCP_SERVER_URL`` -- importing this module must NOT start a server as a side
effect.
"""

import os

from dotenv import load_dotenv
from google.adk.agents import LlmAgent

from agents.coordinator_agent import build_coordinator_agent
from agents.data_agent import build_data_agent
from agents.tracing import ToolCallTracer


def build_root_agent(mcp_server_url: str, tracer=None) -> LlmAgent:
    """Build the assembled customer-support root agent.

    Constructs a fresh ``customer_data_agent`` (via ``build_data_agent``) and a
    fresh ``customer_support_coordinator`` (via ``build_coordinator_agent``)
    wired together against ``mcp_server_url`` and sharing one tracer, then
    returns the coordinator -- the root, chat-mode agent.

    Args:
        mcp_server_url: URL of the running MCP server's Streamable HTTP
            endpoint (e.g. "http://127.0.0.1:5001/mcp").
        tracer: an optional ``ToolCallTracer`` shared across both agents. When
            ``None``, a fresh ``ToolCallTracer()`` is created internally so a
            standalone ``adk web`` deployment still traces cleanly.
    """
    tracer_to_use = tracer if tracer is not None else ToolCallTracer()
    data_agent = build_data_agent(mcp_server_url, tracer_to_use)
    coordinator_agent = build_coordinator_agent(data_agent, tracer_to_use)
    return coordinator_agent


# Load .env (python-dotenv) so OPENAI_API_KEY / GOOGLE_API_KEY and an optional
# MCP_SERVER_URL override are available when `adk web` imports this module.
# Same pattern as tests/integration/conftest.py and the notebooks.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(_REPO_ROOT, ".env"))

# The object `adk web` imports directly. Assumes src/mcp_server.py is already
# running separately on this URL -- no server is started here.
root_agent = build_root_agent(
    mcp_server_url=os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:5001/mcp")
)
