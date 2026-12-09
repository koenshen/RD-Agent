import pytest

from rdagent.scenarios.qlib.experiment.csi300_api import resolve_api


def test_six_exports_override_other_routes_and_apply_idempotently():
    env = {
        "LLM_BASE_URL": "[https://chat.invalid/v1](https://chat.invalid/v1)",
        "LLM_API_KEY": "test-chat-key",
        "LLM_MODEL_NAME": "org/new-chat",
        "EMBEDDING_BASE_URL": "[endpoint](https://embedding.invalid/v1/embeddings)",
        "EMBEDDING_API_KEY": "test-embedding-key",
        "EMBEDDING_MODEL": "org/vectors",
        "OPENAI_BASE_URL": "https://previous.invalid/v1",
        "OPENAI_API_KEY": "previous",
        "LITELLM_CHAT_MODEL": "openai/previous",
        "LITELLM_PROXY_API_KEY": "previous",
        "LITELLM_EMBEDDING_MODEL": "litellm_proxy/previous",
    }
    config = resolve_api(env)
    config.apply(env)
    assert resolve_api(env) == config
    assert env["OPENAI_API_BASE"] == env["OPENAI_BASE_URL"] == "https://chat.invalid/v1"
    assert env["LITELLM_PROXY_API_BASE"] == "https://embedding.invalid/v1"
    assert env["CHAT_MODEL"] == env["LITELLM_CHAT_MODEL"] == "openai/org/new-chat"
    assert env["EMBEDDING_MODEL"] == env["LITELLM_EMBEDDING_MODEL"] == "litellm_proxy/org/vectors"
    assert (env["OPENAI_API_KEY"], env["LITELLM_PROXY_API_KEY"]) == ("test-chat-key", "test-embedding-key")
    assert "test-chat-key" not in repr(config)
    assert "test-embedding-key" not in repr(config.log_settings())


def test_missing_chat_model_is_reported_instead_of_using_a_default():
    with pytest.raises(ValueError, match="LLM_MODEL_NAME"):
        resolve_api({"LLM_BASE_URL": "https://chat.invalid/v1", "EMBEDDING_BASE_URL": "https://embed.invalid/v1"})
