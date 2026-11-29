"""C10: Azure OpenAI, Anthropic on Bedrock / Vertex and Gemini on Vertex report their own provider."""

from __future__ import annotations

import pytest
from conftest import (
    ANTHROPIC_MODEL,
    anthropic_handler,
    flushed_events,
    httpx,
    openai_handler,
)

from spendbook import track
from spendbook.integrations._core import client_provider

MSGS = [{"role": "user", "content": "hi"}]


def test_azure_openai_reports_azure_openai(sdk, ingest):
    import openai

    client = openai.AzureOpenAI(
        api_key="az-test-key",
        azure_endpoint="http://azure.test",
        api_version="2024-10-21",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(openai_handler)),
    )
    with track(customer_id="cust_az"):
        client.chat.completions.create(model="my-deployment", messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "azure_openai"
    assert ev["input_tokens"] == 20 and ev["customer_id"] == "cust_az"


async def test_async_azure_openai_reports_azure_openai(sdk, ingest):
    import openai

    client = openai.AsyncAzureOpenAI(
        api_key="az-test-key",
        azure_endpoint="http://azure.test",
        api_version="2024-10-21",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)),
    )
    await client.responses.create(model="my-deployment", input="hi")
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "azure_openai"


def test_plain_openai_still_reports_openai(sdk, ingest):
    import openai

    client = openai.OpenAI(
        api_key="sk-test",
        base_url="http://openai.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(openai_handler)),
    )
    client.chat.completions.create(model="gpt-test", messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "openai"


def test_anthropic_bedrock_reports_bedrock(sdk, ingest):
    import anthropic

    pytest.importorskip("boto3")
    client = anthropic.AnthropicBedrock(
        aws_access_key="AKIATEST",
        aws_secret_key="secret-test",
        aws_region="us-east-1",
        base_url="http://bedrock.test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(anthropic_handler)),
    )
    client.messages.create(model="anthropic.claude-test-v1:0", max_tokens=10, messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "bedrock"
    assert ev["input_tokens"] == 100 and ev["cache_write_tokens"] == 30


def test_anthropic_vertex_reports_vertex(sdk, ingest):
    import anthropic

    client = anthropic.AnthropicVertex(
        access_token="ya29.test",
        project_id="proj-test",
        region="us-east5",
        base_url="http://vertex.test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(anthropic_handler)),
    )
    with client.messages.stream(model="claude-test@20250101", max_tokens=10, messages=MSGS) as stream:
        stream.until_done()
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "vertex" and ev["streamed"] is True
    assert ev["model"] == ANTHROPIC_MODEL


def test_gemini_on_vertex_reports_vertex(sdk, ingest):
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    def handler(request):
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "index": 0}],
                "modelVersion": "gemini-test",
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12},
            },
        )

    client = genai.Client(
        vertexai=True,
        api_key="vertex-express-test",
        http_options=types.HttpOptions(
            base_url="http://vertex.test", httpx_client=httpx.Client(transport=httpx.MockTransport(handler))
        ),
    )
    client.models.generate_content(model="gemini-test", contents="hi")
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "vertex" and ev["input_tokens"] == 10


def test_client_provider_falls_back_to_default():
    class Resource:
        _client = object()

    assert client_provider(Resource(), "openai") == "openai"
    assert client_provider(object(), "anthropic") == "anthropic"
