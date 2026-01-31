# LLM Bedrock GPT-OSS Plugin Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an LLM plugin that adds support for GPT-OSS models (120b and 20b) on AWS Bedrock.

**Architecture:** Single-file plugin using boto3's Bedrock Converse API. One model class handles both models. Streaming and non-streaming responses supported.

**Tech Stack:** Python, llm library, boto3, pydantic

---

## Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `llm_bedrock_gpt_oss.py` (skeleton)

**Step 1: Write pyproject.toml**

```toml
[project]
name = "llm-bedrock-gpt-oss"
version = "0.1.0"
description = "LLM plugin for GPT-OSS models on AWS Bedrock"
readme = "README.md"
license = {text = "Apache-2.0"}
dependencies = [
    "llm",
    "boto3 >=1.34.55",
    "pydantic >= 2.0",
]

[project.entry-points.llm]
bedrock_gpt_oss = "llm_bedrock_gpt_oss"
```

**Step 2: Write skeleton module**

```python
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
```

**Step 3: Install in development mode**

Run: `pip install -e .`
Expected: Successful installation

**Step 4: Verify plugin is registered**

Run: `llm plugins`
Expected: Shows `llm-bedrock-gpt-oss` in the list

**Step 5: Commit**

```bash
git add pyproject.toml llm_bedrock_gpt_oss.py
git commit -m "feat: add project skeleton with plugin entry point"
```

---

## Task 2: Model Registration

**Files:**
- Modify: `llm_bedrock_gpt_oss.py`

**Step 1: Write test for model registration**

Create `tests/test_registration.py`:

```python
import llm


def test_models_registered():
    models = {m.model_id for m in llm.get_models()}
    assert "openai.gpt-oss-120b-1:0" in models
    assert "openai.gpt-oss-20b-1:0" in models


def test_aliases_registered():
    model_120b = llm.get_model("bedrock-gpt-oss-120b")
    assert model_120b.model_id == "openai.gpt-oss-120b-1:0"

    model_20b = llm.get_model("bedrock-gpt-oss-20b")
    assert model_20b.model_id == "openai.gpt-oss-20b-1:0"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_registration.py -v`
Expected: FAIL - models not found

**Step 3: Implement model registration**

Update `register_models` in `llm_bedrock_gpt_oss.py`:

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

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_registration.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add llm_bedrock_gpt_oss.py tests/
git commit -m "feat: register gpt-oss-120b and gpt-oss-20b models"
```

---

## Task 3: Non-Streaming Execute (with mocked Bedrock)

**Files:**
- Modify: `llm_bedrock_gpt_oss.py`
- Create: `tests/test_execute.py`

**Step 1: Write test for non-streaming execute**

```python
from unittest.mock import MagicMock, patch

import llm


@patch("llm_bedrock_gpt_oss.boto3")
def test_execute_non_streaming(mock_boto3):
    # Setup mock
    mock_client = MagicMock()
    mock_boto3.client.return_value = mock_client
    mock_client.converse.return_value = {
        "output": {
            "message": {
                "content": [{"text": "Hello from GPT-OSS!"}]
            }
        },
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }

    # Execute
    model = llm.get_model("bedrock-gpt-oss-120b")
    response = model.prompt("Say hello", stream=False)
    text = response.text()

    # Verify
    assert text == "Hello from GPT-OSS!"
    mock_boto3.client.assert_called_once_with("bedrock-runtime")
    mock_client.converse.assert_called_once()

    # Check the call args
    call_kwargs = mock_client.converse.call_args[1]
    assert call_kwargs["modelId"] == "openai.gpt-oss-120b-1:0"
    assert call_kwargs["messages"] == [{"role": "user", "content": [{"text": "Say hello"}]}]
    assert call_kwargs["inferenceConfig"] == {"maxTokens": 4096}
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_execute.py::test_execute_non_streaming -v`
Expected: FAIL - NotImplementedError

**Step 3: Implement non-streaming execute**

Update `llm_bedrock_gpt_oss.py`:

```python
def execute(self, prompt, stream, response, conversation):
    client = boto3.client("bedrock-runtime")

    messages = [{"role": "user", "content": [{"text": prompt.prompt}]}]

    params = {
        "modelId": self.model_id,
        "messages": messages,
        "inferenceConfig": {"maxTokens": prompt.options.max_tokens},
    }

    if not stream:
        bedrock_response = client.converse(**params)
        response.response_json = bedrock_response
        yield bedrock_response["output"]["message"]["content"][-1]["text"]
        self.set_usage(response)
    else:
        raise NotImplementedError("Streaming not yet implemented")

def set_usage(self, response):
    if not hasattr(response, "set_usage"):
        return
    usage = response.response_json.get("usage", {})
    if usage:
        response.set_usage(
            input=usage.get("inputTokens", 0),
            output=usage.get("outputTokens", 0),
        )
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_execute.py::test_execute_non_streaming -v`
Expected: PASS

**Step 5: Commit**

```bash
git add llm_bedrock_gpt_oss.py tests/test_execute.py
git commit -m "feat: implement non-streaming execute with Bedrock Converse API"
```

---

## Task 4: Streaming Execute

**Files:**
- Modify: `llm_bedrock_gpt_oss.py`
- Modify: `tests/test_execute.py`

**Step 1: Write test for streaming execute**

Add to `tests/test_execute.py`:

```python
@patch("llm_bedrock_gpt_oss.boto3")
def test_execute_streaming(mock_boto3):
    # Setup mock
    mock_client = MagicMock()
    mock_boto3.client.return_value = mock_client

    # Simulate streaming events
    mock_client.converse_stream.return_value = {
        "stream": [
            {"contentBlockDelta": {"delta": {"text": "Hello "}}},
            {"contentBlockDelta": {"delta": {"text": "world!"}}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5}}},
        ]
    }

    # Execute
    model = llm.get_model("bedrock-gpt-oss-120b")
    response = model.prompt("Say hello", stream=True)
    text = response.text()

    # Verify
    assert text == "Hello world!"
    mock_client.converse_stream.assert_called_once()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_execute.py::test_execute_streaming -v`
Expected: FAIL - NotImplementedError

**Step 3: Implement streaming execute**

Update the `execute` method in `llm_bedrock_gpt_oss.py`:

```python
def execute(self, prompt, stream, response, conversation):
    client = boto3.client("bedrock-runtime")

    messages = [{"role": "user", "content": [{"text": prompt.prompt}]}]

    params = {
        "modelId": self.model_id,
        "messages": messages,
        "inferenceConfig": {"maxTokens": prompt.options.max_tokens},
    }

    if stream:
        bedrock_response = client.converse_stream(**params)
        response.response_json = {"stream": []}
        for event in bedrock_response["stream"]:
            response.response_json["stream"].append(event)
            if "contentBlockDelta" in event:
                yield event["contentBlockDelta"]["delta"]["text"]
        self.set_usage_from_stream(response)
    else:
        bedrock_response = client.converse(**params)
        response.response_json = bedrock_response
        yield bedrock_response["output"]["message"]["content"][-1]["text"]
        self.set_usage(response)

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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_execute.py::test_execute_streaming -v`
Expected: PASS

**Step 5: Commit**

```bash
git add llm_bedrock_gpt_oss.py tests/test_execute.py
git commit -m "feat: implement streaming execute"
```

---

## Task 5: System Prompt Support

**Files:**
- Modify: `llm_bedrock_gpt_oss.py`
- Modify: `tests/test_execute.py`

**Step 1: Write test for system prompt**

Add to `tests/test_execute.py`:

```python
@patch("llm_bedrock_gpt_oss.boto3")
def test_execute_with_system_prompt(mock_boto3):
    # Setup mock
    mock_client = MagicMock()
    mock_boto3.client.return_value = mock_client
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Ahoy!"}]}},
        "usage": {"inputTokens": 15, "outputTokens": 3},
    }

    # Execute with system prompt
    model = llm.get_model("bedrock-gpt-oss-120b")
    response = model.prompt("Say hello", system="You are a pirate", stream=False)
    text = response.text()

    # Verify system prompt was passed
    call_kwargs = mock_client.converse.call_args[1]
    assert call_kwargs["system"] == [{"text": "You are a pirate"}]
    assert text == "Ahoy!"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_execute.py::test_execute_with_system_prompt -v`
Expected: FAIL - system key not in params

**Step 3: Implement system prompt support**

Update `execute` method - add after building params:

```python
def execute(self, prompt, stream, response, conversation):
    client = boto3.client("bedrock-runtime")

    messages = [{"role": "user", "content": [{"text": prompt.prompt}]}]

    params = {
        "modelId": self.model_id,
        "messages": messages,
        "inferenceConfig": {"maxTokens": prompt.options.max_tokens},
    }

    if prompt.system:
        params["system"] = [{"text": prompt.system}]

    # ... rest of method unchanged
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_execute.py::test_execute_with_system_prompt -v`
Expected: PASS

**Step 5: Commit**

```bash
git add llm_bedrock_gpt_oss.py tests/test_execute.py
git commit -m "feat: add system prompt support"
```

---

## Task 6: Conversation History

**Files:**
- Modify: `llm_bedrock_gpt_oss.py`
- Modify: `tests/test_execute.py`

**Step 1: Write test for conversation history**

Add to `tests/test_execute.py`:

```python
@patch("llm_bedrock_gpt_oss.boto3")
def test_execute_with_conversation(mock_boto3):
    # Setup mock
    mock_client = MagicMock()
    mock_boto3.client.return_value = mock_client
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Your name is Alice."}]}},
        "usage": {"inputTokens": 30, "outputTokens": 10},
    }

    # Start a conversation
    model = llm.get_model("bedrock-gpt-oss-120b")

    # First turn - mock the response
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Nice to meet you, Alice!"}]}},
        "usage": {"inputTokens": 15, "outputTokens": 8},
    }
    response1 = model.prompt("My name is Alice", stream=False)
    _ = response1.text()

    # Second turn in same conversation
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Your name is Alice."}]}},
        "usage": {"inputTokens": 30, "outputTokens": 10},
    }
    response2 = model.prompt("What is my name?", stream=False, conversation=response1.conversation)
    text2 = response2.text()

    # Verify conversation history was passed
    call_kwargs = mock_client.converse.call_args[1]
    messages = call_kwargs["messages"]

    assert len(messages) == 3
    assert messages[0] == {"role": "user", "content": [{"text": "My name is Alice"}]}
    assert messages[1] == {"role": "assistant", "content": [{"text": "Nice to meet you, Alice!"}]}
    assert messages[2] == {"role": "user", "content": [{"text": "What is my name?"}]}
    assert text2 == "Your name is Alice."
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_execute.py::test_execute_with_conversation -v`
Expected: FAIL - conversation history not included

**Step 3: Implement conversation history**

Add `build_messages` method and update `execute`:

```python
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
                yield event["contentBlockDelta"]["delta"]["text"]
        self.set_usage_from_stream(response)
    else:
        bedrock_response = client.converse(**params)
        response.response_json = bedrock_response
        yield bedrock_response["output"]["message"]["content"][-1]["text"]
        self.set_usage(response)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_execute.py::test_execute_with_conversation -v`
Expected: PASS

**Step 5: Commit**

```bash
git add llm_bedrock_gpt_oss.py tests/test_execute.py
git commit -m "feat: add conversation history support"
```

---

## Task 7: README Documentation

**Files:**
- Create: `README.md`

**Step 1: Write README**

```markdown
# llm-bedrock-gpt-oss

[![PyPI](https://img.shields.io/pypi/v/llm-bedrock-gpt-oss.svg)](https://pypi.org/project/llm-bedrock-gpt-oss/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/YOUR_USERNAME/llm-bedrock-gpt-oss/blob/main/LICENSE)

Plugin for [LLM](https://llm.datasette.io/) adding support for GPT-OSS models on AWS Bedrock.

## Installation

Install this plugin in the same environment as LLM:

```bash
llm install llm-bedrock-gpt-oss
```

## Configuration

Configure AWS credentials using standard boto3 environment variables:

```bash
export AWS_DEFAULT_REGION=us-west-2
export AWS_PROFILE=personal
```

## Usage

Query the models:

```bash
llm -m bedrock-gpt-oss-120b "Ten great names for a pet robot"
```

```bash
llm -m bedrock-gpt-oss-20b "Write a haiku about coding"
```

## Options

- `max_tokens`, default 4096: Maximum number of tokens to generate

```bash
llm -m bedrock-gpt-oss-120b -o max_tokens 100 "Be brief: what is Python?"
```

## Models

| Alias | Model ID |
|-------|----------|
| `bedrock-gpt-oss-120b` | `openai.gpt-oss-120b-1:0` |
| `bedrock-gpt-oss-20b` | `openai.gpt-oss-20b-1:0` |
```

**Step 2: Verify README renders correctly**

Run: `python -m markdown README.md > /dev/null && echo "Valid markdown"`
Expected: Valid markdown (or just visually inspect)

**Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with installation and usage instructions"
```

---

## Task 8: Integration Test (Manual)

**Files:** None (manual verification)

**Step 1: Ensure AWS credentials are configured**

Run: `aws sts get-caller-identity`
Expected: Shows your AWS account info

**Step 2: Test non-streaming**

Run: `llm -m bedrock-gpt-oss-20b "Say hello in exactly 3 words" --no-stream`
Expected: A 3-word greeting (or reasonable attempt)

**Step 3: Test streaming**

Run: `llm -m bedrock-gpt-oss-120b "Count from 1 to 5"`
Expected: Streaming output counting 1 to 5

**Step 4: Test with system prompt**

Run: `llm -m bedrock-gpt-oss-20b -s "You are a pirate" "Say hello"`
Expected: Pirate-themed greeting

**Step 5: Test conversation**

Run:
```bash
llm -m bedrock-gpt-oss-20b "My name is Alice" -c
# Note the conversation ID, then:
llm -m bedrock-gpt-oss-20b "What is my name?" --cid <conversation_id>
```
Expected: Model remembers the name is Alice

**Step 6: Tag release**

```bash
git tag v0.1.0
git push origin main --tags
```
