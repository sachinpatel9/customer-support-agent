"""Customer Data Agent (Module 1).

The single agent in the system with MCP / database access. It exposes the
customer-management tools served by `src/mcp_server.py` over Streamable HTTP
and is meant to be attached to a coordinator (Module 2) via
`sub_agents=[...]`; hence `mode='single_turn'`.
"""

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

_INSTRUCTION = """\
You are the customer_data_agent. You are the ONLY agent in this system with
MCP access to the customer database, so every customer data request must be
served by you using your MCP tools -- never guess or fabricate data.

Available MCP tools:
- get_customer: look up a single customer by id (read).
- add_customer: create a new customer (write).
- update_customer: change an existing customer's fields (write).
- disable_customer: mark a customer disabled (write).
- activate_customer: mark a customer active (write).

Select the single correct tool for the request.

CRITICAL verify-after-write rule: after ANY write tool call
(add_customer, update_customer, disable_customer, activate_customer), you MUST
immediately call get_customer for the affected customer to re-fetch the record
and confirm the change actually landed in the database before you give a final
answer. Do not report success based on the write response alone -- always
re-read with get_customer first.
"""


def build_data_agent(mcp_server_url: str, tracer, model=None) -> LlmAgent:
    """Build the customer data agent wired to a live MCP server.

    Args:
        mcp_server_url: URL of the running MCP server's Streamable HTTP
            endpoint (e.g. "http://127.0.0.1:PORT/mcp").
        tracer: a ToolCallTracer; its ``.bind(agent_name)`` closure is
            installed as the agent's after_tool_callback.
        model: optional model override (tests inject a FakeLlm). Defaults to
            LiteLlm(model="openai/gpt-4o") when not provided.
    """
    if model is None:
        model = LiteLlm(model="openai/gpt-4o")

    return LlmAgent(
        name="customer_data_agent",
        model=model,
        mode="single_turn",
        instruction=_INSTRUCTION,
        tools=[
            McpToolset(
                connection_params=StreamableHTTPConnectionParams(url=mcp_server_url)
            )
        ],
        after_tool_callback=tracer.bind("customer_data_agent"),
    )
