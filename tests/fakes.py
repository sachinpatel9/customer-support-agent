"""Test doubles for ADK-based agent tests (Module 0).

`FakeLlm` is a pydantic-based `BaseLlm` subclass that yields a scripted queue
of `LlmResponse` objects, one per `generate_content_async` call.
"""

from typing import AsyncGenerator, List

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse


class FakeLlm(BaseLlm):
    """A BaseLlm test double that replays a scripted list of responses.

    Each `generate_content_async` call pops the next `LlmResponse` off the
    front of `responses` and yields exactly that one response (non-streaming
    semantics). A call made after the queue is exhausted raises RuntimeError.
    """

    model: str = "fake-llm"
    responses: List[LlmResponse] = []

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if not self.responses:
            raise RuntimeError(
                "FakeLlm response script exhausted: generate_content_async was "
                "called with no remaining scripted LlmResponse. Add more "
                "responses to the FakeLlm(responses=[...]) queue."
            )
        response = self.responses.pop(0)
        yield response
