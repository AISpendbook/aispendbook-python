"""boto3 bedrock-runtime (Converse / InvokeModel) through botocore's Stubber; no AWS calls."""

from __future__ import annotations

import io

import pytest
from conftest import flushed_events

from spendbook import track

boto3 = pytest.importorskip("boto3")
from botocore.response import StreamingBody  # noqa: E402
from botocore.stub import Stubber  # noqa: E402

MODEL_ID = "us.anthropic.claude-test-v1:0"


def runtime_client():
    return boto3.client(
        "bedrock-runtime", region_name="us-east-1", aws_access_key_id="AKIATEST", aws_secret_access_key="secret"
    )


def test_converse_records_usage_as_bedrock(sdk, ingest):
    client = runtime_client()
    with Stubber(client) as stub:
        stub.add_response(
            "converse",
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 40,
                    "outputTokens": 12,
                    "totalTokens": 152,
                    "cacheReadInputTokens": 80,
                    "cacheWriteInputTokens": 20,
                },
                "metrics": {"latencyMs": 120},
                "ResponseMetadata": {"RequestId": "req-bedrock-1", "HTTPStatusCode": 200},
            },
        )
        with track(customer_id="eu_tenant", feature="chat"):
            client.converse(modelId=MODEL_ID, messages=[{"role": "user", "content": [{"text": "hi"}]}])
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "bedrock" and ev["model"] == MODEL_ID
    assert ev["input_tokens"] == 40 and ev["output_tokens"] == 12
    assert ev["cache_read_tokens"] == 80 and ev["cache_write_tokens"] == 20
    assert ev["customer_id"] == "eu_tenant" and ev["feature"] == "chat"


def test_invoke_model_reads_token_headers_without_touching_body(sdk, ingest):
    client = runtime_client()
    body = b'{"content": []}'
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {
                "body": StreamingBody(io.BytesIO(body), len(body)),
                "contentType": "application/json",
                "ResponseMetadata": {
                    "RequestId": "req-bedrock-2",
                    "HTTPStatusCode": 200,
                    "HTTPHeaders": {
                        "x-amzn-bedrock-input-token-count": "321",
                        "x-amzn-bedrock-output-token-count": "54",
                    },
                },
            },
        )
        result = client.invoke_model(modelId=MODEL_ID, body=b"{}")
    assert result["body"].read() == body  # caller still owns the full body
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "bedrock" and ev["input_tokens"] == 321 and ev["output_tokens"] == 54


def test_bedrock_error_is_recorded_and_reraised(sdk, ingest):
    client = runtime_client()
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        with pytest.raises(client.exceptions.ThrottlingException):
            client.converse(modelId=MODEL_ID, messages=[{"role": "user", "content": [{"text": "hi"}]}])
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "ThrottlingException"


def test_other_aws_services_are_not_observed(sdk, ingest):
    client = boto3.client("sts", region_name="us-east-1", aws_access_key_id="AKIATEST", aws_secret_access_key="x")
    with Stubber(client) as stub:
        stub.add_response("get_caller_identity", {"Account": "123456789012", "Arn": "arn:aws:iam::1:user/x"})
        client.get_caller_identity()
    assert flushed_events(ingest) == []
