from unittest.mock import Mock, call

import pytest
from litellm.types.utils import ModelResponse, ModelResponseStream

from rdagent.oai.backend import litellm as backend


def test_initial_settings_snapshot_contains_only_public_fields(monkeypatch):
    settings = backend.LiteLLMSettings.model_construct(
        chat_model="openai/test-chat",
        embedding_model="litellm_proxy/test-embedding",
        reasoning_effort="low",
        enable_response_schema=True,
        chat_max_tokens=1024,
        chat_temperature=0.5,
        chat_stream=False,
        openai_api_key="synthetic-chat-key",
        chat_openai_api_key="synthetic-override-key",
        embedding_openai_api_key="synthetic-embedding-key",
        embedding_openai_base_url="https://example.invalid/?token=synthetic-url-token",
        chat_model_map={"coding": {"model": "test-chat", "api_key": "synthetic-route-key"}},
    )
    log = Mock()
    monkeypatch.setattr(backend, "logger", log)
    monkeypatch.setattr(backend, "LITELLM_SETTINGS", settings)
    monkeypatch.setattr(backend.LiteLLMAPIBackend, "_has_logged_settings", False)

    for _ in range(2):
        backend.LiteLLMAPIBackend(
            use_chat_cache=False, dump_chat_cache=False, use_embedding_cache=False, dump_embedding_cache=False
        )

    log.log_object.assert_called_once()
    snapshot = log.log_object.call_args.args[0]
    assert snapshot == {
        "chat_model": "openai/test-chat",
        "embedding_model": "litellm_proxy/test-embedding",
        "reasoning_effort": "low",
        "enable_response_schema": True,
        "chat_max_tokens": 1024,
        "chat_temperature": 0.5,
        "chat_stream": False,
    }
    assert log.log_object.call_args.kwargs == {"tag": "LITELLM_SETTINGS"}
    log.info.assert_called_once_with(f"LiteLLM settings {snapshot}")


def run_offline_chat(monkeypatch, response, *, stream, include_usage):
    model = "openai/test-chat"
    settings = backend.LiteLLMSettings.model_construct(
        chat_model=model, chat_stream=stream, chat_include_usage=include_usage, log_llm_chat_content=False
    )
    log = Mock()
    completion = Mock(return_value=response)
    counter = Mock(side_effect=[13, 2])
    monkeypatch.setattr(backend, "logger", log)
    monkeypatch.setattr(backend, "LITELLM_SETTINGS", settings)
    monkeypatch.setattr(backend.LiteLLMAPIBackend, "_has_logged_settings", True)
    monkeypatch.setattr(backend, "completion", completion)
    monkeypatch.setattr(backend, "completion_cost", Mock(return_value=0.0))
    monkeypatch.setattr(backend, "token_counter", counter)
    client = backend.LiteLLMAPIBackend(
        use_chat_cache=False, dump_chat_cache=False, use_embedding_cache=False, dump_embedding_cache=False
    )
    messages = [{"role": "user", "content": "Synthetic prompt"}]
    assert client._create_chat_completion_inner_function(messages) == ("answer", "stop")
    assert counter.call_args_list == [call(model=model, messages=messages), call(model=model, text="answer")]
    log.log_object.assert_called_once()
    assert log.log_object.call_args.kwargs == {"tag": "token_cost"}
    snapshot = log.log_object.call_args.args[0]
    assert (snapshot["prompt_tokens"], snapshot["completion_tokens"]) == (13, 2)
    return completion.call_args.kwargs, snapshot


def test_usage_only_stream_chunk_preserves_explicit_cache_zero_and_reasoning_count(monkeypatch):
    usage = {
        "prompt_tokens": 22,
        "completion_tokens": 9,
        "total_tokens": 31,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 6},
    }
    chunks = [
        ModelResponseStream(choices=[{"delta": {"reasoning_content": "synthetic marker"}}]),
        ModelResponseStream(choices=[{"delta": {"content": "ans"}}]),
        ModelResponseStream(choices=[{"delta": {"content": "wer"}, "finish_reason": "stop"}]),
        ModelResponseStream(choices=[], usage=usage),
    ]
    request, snapshot = run_offline_chat(monkeypatch, iter(chunks), stream=True, include_usage=True)
    assert request["stream_options"] == {"include_usage": True}
    assert snapshot["reported_usage"] == usage


@pytest.mark.parametrize("include_usage", [False, True])
def test_stream_without_usage_keeps_local_estimates(monkeypatch, include_usage):
    response = iter([{"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}])
    request, snapshot = run_offline_chat(monkeypatch, response, stream=True, include_usage=include_usage)
    assert request.get("stream_options") == ({"include_usage": True} if include_usage else None)
    assert "reported_usage" not in snapshot


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}])
def test_non_streaming_usage_is_optional(monkeypatch, usage):
    response = ModelResponse(
        choices=[{"message": {"content": "answer", "reasoning_content": "synthetic marker"}, "finish_reason": "stop"}],
        usage=usage,
    )
    request, snapshot = run_offline_chat(monkeypatch, response, stream=False, include_usage=True)
    assert "stream_options" not in request
    if usage is None:
        assert "reported_usage" not in snapshot
    else:
        assert snapshot["reported_usage"] == usage
