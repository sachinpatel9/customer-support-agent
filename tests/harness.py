"""
Shared ADK ``Runner`` test harness (Module 3+).

Generalizes the "build a fresh ``Runner`` + ``InMemorySessionService`` +
session, send one user message, collect the final response text" boilerplate
that was hand-rolled slightly differently in
``tests/unit/test_data_agent.py`` (``_drive_single_turn`` /
``_final_text``), ``tests/unit/test_coordinator_agent.py``
(``_run_coordinator`` / ``_final_text``), and
``tests/integration/test_coordinator_delegation.py`` (``_ask`` /
``_final_text``).

This is test infrastructure, not production code -- like ``tests/fakes.py``
and ``tests/conftest.py`` in prior modules. Module 3's system tests (and any
future tests driving a chat-mode root agent) call
``await run_agent(root_agent, "some question")`` and get back the final
answer text. Tool-call evidence does NOT come from this helper's return
value -- it comes from the shared ``ToolCallTracer`` passed separately to
whatever built the agent (e.g. ``build_root_agent(..., tracer=...)``), so
callers inspect ``tracer.get_records()`` independently.
"""

from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


async def run_agent(agent, query: str, session_id: str = "test") -> str:
    """Drive ``agent`` (a chat-mode root ``LlmAgent``) with a single user
    message and return the concatenated text of the final response.

    Builds a brand-new ``InMemorySessionService`` + session + ``Runner`` on
    every call, so each invocation is fully isolated from any other --
    matching the pattern every prior module's tests hand-rolled themselves.

    Args:
        agent: a chat-mode root ``LlmAgent`` (e.g. the Coordinator returned
            by ``build_root_agent``). Must be runnable directly as a
            ``Runner``'s root agent (``mode="chat"``).
        query: the user's message text.
        session_id: session id to create/use; defaults to "test" since each
            call gets a fresh ``InMemorySessionService`` anyway (no session
            state persists across calls).

    Returns:
        The concatenation (joined by "\\n") of every text part across every
        event the run produced -- the same "final text" shape prior
        modules' ``_final_text`` helpers computed by hand.
    """
    app_name = f"harness_{agent.name}"
    user_id = "test_user"

    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )
    runner = Runner(agent=agent, session_service=session_service, app_name=app_name)

    content = types.Content(role="user", parts=[types.Part(text=query)])
    events = list(
        runner.run(user_id=user_id, session_id=session_id, new_message=content)
    )

    chunks = []
    for event in events:
        event_content = getattr(event, "content", None)
        if not event_content or not event_content.parts:
            continue
        for part in event_content.parts:
            if getattr(part, "text", None):
                chunks.append(part.text)
    return "\n".join(chunks)
