"""
Tests for the not-yet-built `tests/fakes.py` (Module 0 test double).

Contract under test:

    class FakeLlm(google.adk.models.base_llm.BaseLlm):
        FakeLlm(model: str = "fake-llm", responses: list[LlmResponse] = ...)

        A pydantic-based test double (BaseLlm is a pydantic BaseModel, same
        pattern as ADK's real LiteLlm: `model` is a required/defaulted str
        field). Scripted per-test via the `responses` list.

        async def generate_content_async(self, llm_request, stream=False)
            -> AsyncGenerator[LlmResponse, None]

            Non-streaming semantics only (matches BaseLlm's "yields exactly
            one LlmResponse containing the complete model output" mode):
            each call pops the next LlmResponse off the front of the
            configured queue and yields exactly that one response. A call
            made after the queue is exhausted raises a clear, descriptive
            error (e.g. RuntimeError mentioning "FakeLlm" and "exhausted")
            instead of hanging or silently returning nothing -- so a test
            relying on an unscripted call fails loudly at the call site.
"""

import inspect

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from tests.fakes import FakeLlm


def _function_call_response(tool_name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=tool_name, args=args)],
        )
    )


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
    )


class TestFakeLlmIsARealBaseLlm:
    def test_is_instance_of_base_llm(self):
        fake = FakeLlm(responses=[])
        assert isinstance(fake, BaseLlm)

    def test_has_a_model_field_like_other_adk_model_classes(self):
        fake = FakeLlm(model="fake-llm-v1", responses=[])
        assert fake.model == "fake-llm-v1"


class TestFakeLlmYieldsScriptedResponses:
    async def test_yields_scripted_responses_in_order_one_call_each(self):
        fc_response = _function_call_response("get_customer", {"customer_id": 1})
        text_response = _text_response("Customer 1 is Alice Johnson.")
        fake = FakeLlm(responses=[fc_response, text_response])

        request = LlmRequest()

        first_yielded = [r async for r in fake.generate_content_async(request)]
        assert first_yielded == [fc_response]

        second_yielded = [r async for r in fake.generate_content_async(request)]
        assert second_yielded == [text_response]

    async def test_generate_content_async_is_an_async_generator(self):
        fake = FakeLlm(responses=[_text_response("hi")])
        request = LlmRequest()
        gen = fake.generate_content_async(request)
        assert inspect.isasyncgen(gen)
        results = [r async for r in gen]
        assert len(results) == 1

    async def test_accepts_stream_kwarg_without_error(self):
        fake = FakeLlm(responses=[_text_response("hi")])
        request = LlmRequest()
        results = [r async for r in fake.generate_content_async(request, stream=True)]
        assert results == [_text_response("hi")]


class TestFakeLlmExhaustion:
    async def test_call_after_exhausting_script_raises_clear_error(self):
        fake = FakeLlm(responses=[_text_response("only one")])
        request = LlmRequest()

        # consume the single scripted response
        _ = [r async for r in fake.generate_content_async(request)]

        with pytest.raises(RuntimeError, match="(?i)exhaust"):
            async for _ in fake.generate_content_async(request):
                pass

    async def test_empty_script_raises_immediately_on_first_call(self):
        fake = FakeLlm(responses=[])
        request = LlmRequest()
        with pytest.raises(RuntimeError, match="(?i)exhaust"):
            async for _ in fake.generate_content_async(request):
                pass

    async def test_exhaustion_error_mentions_fakellm_for_debuggability(self):
        fake = FakeLlm(responses=[])
        request = LlmRequest()
        with pytest.raises(RuntimeError, match="(?i)fakellm"):
            async for _ in fake.generate_content_async(request):
                pass
