from typing import Optional

import boto3
import llm
from pydantic import Field


@llm.hookimpl
def register_models(register):
    pass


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
