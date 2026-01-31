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
    conversation = model.conversation()

    # First turn - mock the response
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Nice to meet you, Alice!"}]}},
        "usage": {"inputTokens": 15, "outputTokens": 8},
    }
    response1 = conversation.prompt("My name is Alice", stream=False)
    _ = response1.text()

    # Second turn in same conversation
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Your name is Alice."}]}},
        "usage": {"inputTokens": 30, "outputTokens": 10},
    }
    response2 = conversation.prompt("What is my name?", stream=False)
    text2 = response2.text()

    # Verify conversation history was passed
    call_kwargs = mock_client.converse.call_args[1]
    messages = call_kwargs["messages"]

    assert len(messages) == 3
    assert messages[0] == {"role": "user", "content": [{"text": "My name is Alice"}]}
    assert messages[1] == {"role": "assistant", "content": [{"text": "Nice to meet you, Alice!"}]}
    assert messages[2] == {"role": "user", "content": [{"text": "What is my name?"}]}
    assert text2 == "Your name is Alice."
