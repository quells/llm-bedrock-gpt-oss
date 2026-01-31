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
