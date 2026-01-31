from typing import Optional

import boto3
import llm
from pydantic import Field


@llm.hookimpl
def register_models(register):
    register(
        BedrockGptOss("openai.gpt-oss-120b-1:0"),
        aliases=("bedrock-gpt-oss-120b",),
    )
    register(
        BedrockGptOss("openai.gpt-oss-20b-1:0"),
        aliases=("bedrock-gpt-oss-20b",),
    )


class BedrockGptOss(llm.Model):
    can_stream: bool = True

    class Options(llm.Options):
        max_tokens: Optional[int] = Field(
            description="Maximum tokens to generate",
            default=4096,
        )

    def __init__(self, model_id):
        self.model_id = model_id

    def build_messages(self, prompt, conversation):
        messages = []
        if conversation:
            for response in conversation.responses:
                messages.append({
                    "role": "user",
                    "content": [{"text": response.prompt.prompt}]
                })
                messages.append({
                    "role": "assistant",
                    "content": [{"text": response.text()}]
                })
        messages.append({"role": "user", "content": [{"text": prompt.prompt}]})
        return messages

    def execute(self, prompt, stream, response, conversation):
        client = boto3.client("bedrock-runtime")

        messages = self.build_messages(prompt, conversation)

        params = {
            "modelId": self.model_id,
            "messages": messages,
            "inferenceConfig": {"maxTokens": prompt.options.max_tokens},
        }

        if prompt.system:
            params["system"] = [{"text": prompt.system}]

        if stream:
            bedrock_response = client.converse_stream(**params)
            response.response_json = {"stream": []}
            for event in bedrock_response["stream"]:
                response.response_json["stream"].append(event)
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"]["delta"]
                    if "text" in delta:
                        yield delta["text"]
            self.set_usage_from_stream(response)
        else:
            bedrock_response = client.converse(**params)
            response.response_json = bedrock_response
            yield bedrock_response["output"]["message"]["content"][-1]["text"]
            self.set_usage(response)

    def set_usage(self, response):
        if not hasattr(response, "set_usage"):
            return
        usage = response.response_json.get("usage", {})
        if usage:
            response.set_usage(
                input=usage.get("inputTokens", 0),
                output=usage.get("outputTokens", 0),
            )

    def set_usage_from_stream(self, response):
        if not hasattr(response, "set_usage"):
            return
        for event in response.response_json.get("stream", []):
            if "metadata" in event:
                usage = event["metadata"].get("usage", {})
                response.set_usage(
                    input=usage.get("inputTokens", 0),
                    output=usage.get("outputTokens", 0),
                )
                break
