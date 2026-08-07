"""Customer Support Coordinator (Module 2).

The root, user-facing agent. It has NO direct MCP / database access of its
own; instead it wraps the Module 1 ``customer_data_agent`` as a sub-agent.
ADK auto-exposes a ``single_turn`` sub-agent as a callable tool (named after
that sub-agent), so the Coordinator can delegate customer-data work by calling
the ``customer_data_agent`` tool with a single ``request`` string.

Because it is the root agent driven directly by a ``Runner`` (rather than a
sub-agent invoked by someone else), it is built with ``mode='chat'`` -- unlike
``data_agent``'s ``mode='single_turn'``.
"""

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

_INSTRUCTION = """\
You are the customer_support_coordinator, the user-facing assistant for a
customer support system. You have no direct access to the customer database
yourself. Instead, you have one tool: customer_data_agent, which takes a single
string argument named `request` describing, in plain language, what customer
data you need retrieved or changed.

How to decide what to do:
- When the user's request involves retrieving or modifying customer data
  (looking up a customer, adding a customer, updating fields, disabling or
  activating a customer, etc.), you MUST delegate by calling the
  customer_data_agent tool. Pass a clear, self-contained `request` string that
  describes exactly what is needed (including any customer id or field values).
- When the request does NOT involve customer data (general chat, greetings,
  arithmetic, or otherwise unrelated questions), answer the user directly
  yourself, without delegating to customer_data_agent.

Presenting the answer:
- Always base your final answer to the user on what customer_data_agent
  actually returned. Never fabricate customer data and never contradict what
  customer_data_agent reports. If it returns an error or says something could
  not be done, relay that honestly.
"""


def build_coordinator_agent(data_agent, tracer, model=None) -> LlmAgent:
    """Build the customer support coordinator (root agent).

    Args:
        data_agent: the Module 1 ``customer_data_agent`` (an ``LlmAgent`` with
            ``mode='single_turn'``). Passed as the sole sub-agent; ADK auto-
            wraps it into a ``customer_data_agent`` tool -- do NOT also pass it
            via ``tools=``.
        tracer: a ``ToolCallTracer``; its ``.bind(agent_name)`` closure is
            installed as the coordinator's ``after_tool_callback`` so the
            handoff INTO ``customer_data_agent`` is traced as a discrete step.
        model: optional model override (tests inject a ``FakeLlm``). Defaults
            to ``LiteLlm(model="openai/gpt-4o")`` when not provided.
    """
    if model is None:
        model = LiteLlm(model="openai/gpt-4o")

    return LlmAgent(
        name="customer_support_coordinator",
        model=model,
        mode="chat",
        instruction=_INSTRUCTION,
        sub_agents=[data_agent],
        after_tool_callback=tracer.bind("customer_support_coordinator"),
    )
