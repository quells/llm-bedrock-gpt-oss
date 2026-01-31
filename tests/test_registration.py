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
