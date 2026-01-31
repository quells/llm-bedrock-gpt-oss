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

    def execute(self, prompt, stream, response, conversation):
        raise NotImplementedError()
