"""Tool-call tracing for ADK agents (Module 0).

`ToolCallTracer` produces `after_tool_callback`-shaped async closures that
record every tool invocation into a shared, ordered log for later evidence /
screenshots.
"""

import time


class ToolCallTracer:
    """Records tool calls observed via ADK's `after_tool_callback` hook."""

    def __init__(self):
        self.records = []

    def bind(self, agent_name):
        """Return an async callback closure pre-bound with `agent_name`.

        Matches ADK's canonical after_tool_callback call shape exactly:
            callback(tool=..., args=..., tool_context=..., tool_response=...)
        Appends one record to `self.records` and always returns None so it
        never overrides the real tool response.
        """

        async def _callback(tool, args, tool_context, tool_response):
            self.records.append(
                {
                    "agent_name": agent_name,
                    "tool_name": tool.name,
                    "args": args,
                    "result": tool_response,
                    "timestamp": time.time(),
                }
            )
            return None

        return _callback

    def get_records(self):
        """Return the list of recorded tool-call dicts, in call order."""
        return self.records

    def reset(self):
        """Clear all recorded tool calls."""
        self.records = []

    def format_log(self):
        """Return a human-readable, ordered rendering of the trace."""
        if not self.records:
            return "(no tool calls recorded)"
        lines = []
        for i, record in enumerate(self.records, start=1):
            lines.append(
                f"{i}. [{record['agent_name']}] {record['tool_name']}"
                f"\n    args:   {record['args']}"
                f"\n    result: {record['result']}"
            )
        return "\n".join(lines)
