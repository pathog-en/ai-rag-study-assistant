import os
import json
import boto3
from botocore.exceptions import BotoCoreError, ClientError

class BedrockGenerationError(RuntimeError):
    """Raised when Bedrock cannot generate an answer."""
    pass

def generate_answer(prompt: str, system_prompt: str | None = None) -> str:
    if os.getenv("USE_BEDROCK", "true").lower() not in ("1", "true", "yes"):
        raise BedrockGenerationError("Bedrock generation is disabled")

    region = os.getenv("AWS_REGION", "us-east-1")
    model_id = os.getenv(
        "BEDROCK_MODEL_ID",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    )

    try:
        client = boto3.client("bedrock-runtime", region_name=region)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "temperature": 0.2,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": prompt}]}
            ],
        }
        if system_prompt:
            body["system"] = system_prompt

        resp = client.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            accept="application/json",
            contentType="application/json",
        )

        data = json.loads(resp["body"].read())
        # Claude returns content list
        return data["content"][0]["text"]

    except Exception as e:
        raise BedrockGenerationError("Bedrock generation failed") from e
