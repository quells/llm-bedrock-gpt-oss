# LLM Bedrock GPT-OSS Plugin Design

## Overview

An LLM plugin that adds support for GPT-OSS models available through AWS Bedrock.

## Scope

**Initial version - basic text only:**
- Text prompts and responses
- Streaming support
- `max_tokens` option
- System prompt support
- Conversation history

**Not in scope for v0.1:**
- Image/document attachments
- Custom model ID override option

## Models

| Model ID | Alias |
|----------|-------|
| `openai.gpt-oss-120b-1:0` | `bedrock-gpt-oss-120b` |
| `openai.gpt-oss-20b-1:0` | `bedrock-gpt-oss-20b` |

## Project Structure

```
llm_bedrock_gpt_oss.py   # Single module with all code
pyproject.toml           # Package metadata and dependencies
README.md                # Usage documentation
```

## Dependencies

- `llm` - core LLM library
- `boto3 >=1.34.55` - AWS SDK for Bedrock API
- `pydantic >= 2.0` - Options validation

## Implementation

### Model Registration

```python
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
```

### Model Class

```python
class BedrockGptOss(llm.Model):
    can_stream: bool = True

    class Options(llm.Options):
        max_tokens: Optional[int] = Field(
            description="Maximum tokens to generate",
            default=4096,
        )

    def __init__(self, model_id):
        self.model_id = model_id
```

### Bedrock API Integration

Uses the Bedrock Converse API (`converse` and `converse_stream`):

```python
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
        for event in bedrock_response["stream"]:
            if "contentBlockDelta" in event:
                yield event["contentBlockDelta"]["delta"]["text"]
    else:
        bedrock_response = client.converse(**params)
        yield bedrock_response["output"]["message"]["content"][-1]["text"]
```

### Message Building

Handles conversation history by iterating prior responses and creating alternating user/assistant message pairs.

### Token Usage

Extracts `inputTokens` and `outputTokens` from response metadata via `response.set_usage()`.

## Configuration

Users configure AWS credentials via standard boto3 environment variables:

```bash
export AWS_DEFAULT_REGION=us-west-2
export AWS_PROFILE=personal
```

## Usage

```bash
llm install llm-bedrock-gpt-oss
llm -m bedrock-gpt-oss-120b "Hello, world"
llm -m bedrock-gpt-oss-20b -o max_tokens 100 "Write a haiku"
```
