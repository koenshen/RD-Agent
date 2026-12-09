import json

import pytest

from scripts import csi300_study as study


@pytest.fixture
def study_setup(tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    root.mkdir()
    provider = tmp_path / "market"
    log = tmp_path / "course.txt"
    (root / "data_summary.json").write_text("{}")
    monkeypatch.setattr(study, "REPO", tmp_path)
    monkeypatch.setattr(study, "_protocol", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(study, "_versions", lambda: {})
    monkeypatch.setattr(study, "_git_sha", lambda: "ab1234")
    exported = {
        "LLM_MODEL_NAME": "lab/Model-B",
        "LLM_BASE_URL": "https://user:private@chat.invalid/v1/chat/completions?sig=privsig",
        "LLM_API_KEY": "secret-chat",
        "EMBEDDING_MODEL": "lab/Vector-B",
        "EMBEDDING_BASE_URL": "https://embed.invalid/v1/embeddings",
        "EMBEDDING_API_KEY": "secret-embed",
        "LITELLM_CHAT_INCLUDE_USAGE": "True",
    }
    for key, value in exported.items():
        monkeypatch.setenv(key, value)
    calls = []

    def no_experiment(root, provider, group, protocol, journal, lock, route, child_env):
        calls.append((group, route, child_env))
        return True

    monkeypatch.setattr(study, "_run_group", no_experiment)
    start = ["start", "--log", str(log), "--output-root", str(root), "--provider-uri", str(provider)]
    return log, start, calls


def test_start_and_resume_use_one_sanitized_route(study_setup, monkeypatch):
    log, start, calls = study_setup
    assert study.main(start) == 0
    expected = {
        "chat_model": "lab/Model-B", "chat_base": "https://chat.invalid/v1",
        "embedding_model": "lab/Vector-B", "embedding_base": "https://embed.invalid/v1",
    }
    assert {group for group, _, _ in calls} == set(study.GROUPS)
    for _, route, env in calls:
        assert route == expected
        assert env["CHAT_MODEL"] == "openai/lab/Model-B"
        assert env["LITELLM_EMBEDDING_MODEL"] == "litellm_proxy/lab/Vector-B"
        assert env["LITELLM_PROXY_API_KEY"] == "secret-embed"
    journal = [json.loads(line) for line in log.read_text().splitlines()]
    assert journal[0]["format"] == 2
    assert journal[0]["api"] == journal[1]["api"]
    assert journal[1]["chat_model"] == expected["chat_model"]
    assert journal[1]["embedding_model"] == expected["embedding_model"]
    assert journal[1]["api"]["LITELLM_CHAT_INCLUDE_USAGE"] is True
    for private_value in ("secret-embed", "secret-chat", "user:private", "privsig"):
        assert private_value not in log.read_text()

    monkeypatch.setenv("LLM_API_KEY", "rotated")
    monkeypatch.setenv("LITELLM_CHAT_INCLUDE_USAGE", "off")
    assert study.main(["resume", "--log", str(log)]) == 0
    supervisors = [r for r in map(json.loads, log.read_text().splitlines()) if r["event"] == "supervisor"]
    assert len(supervisors) == 2
    assert supervisors[-1]["api"]["LITELLM_CHAT_INCLUDE_USAGE"] is False
    assert calls[-1][2]["OPENAI_API_KEY"] == "rotated"


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("LLM_MODEL_NAME", "other-chat"), ("EMBEDDING_MODEL", "other-embedding"),
        ("LLM_BASE_URL", "https://another.invalid/v1"), ("EMBEDDING_BASE_URL", "https://another.invalid/v1"),
    ],
)
def test_resume_rejects_different_route_before_writing(study_setup, monkeypatch, setting, value):
    log, start, calls = study_setup
    assert study.main(start) == 0
    original = log.read_bytes()
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match="Cannot resume"):
        study.main(["resume", "--log", str(log)])
    assert log.read_bytes() == original and len(calls) == len(study.GROUPS)


def test_v1_journal_uses_wire_names_and_legacy_embeddings_endpoint():
    route = dict(chat_model="old-chat", chat_base="https://chat.invalid/v1",
                 embedding_model="old-embedding", embedding_base="https://embedding.invalid/v1")
    history = [
        {"event": "study", "format": 1, "api": {**route, "embedding_base": route["embedding_base"] + "/embeddings"}},
        {"event": "supervisor", "chat_model": route["chat_model"], "embedding_model": route["embedding_model"]},
    ]
    study._check_resume_route(history, route)
    with pytest.raises(ValueError, match="chat_model"):
        study._check_resume_route(history, {**route, "chat_model": "new-chat"})


def test_frozen_search_requires_its_recorded_route(tmp_path, monkeypatch):
    protocol = {"research_panel_sha256": "fixture"}
    selection = {"mode": "factor", "protocol": protocol, "api": {"chat_model": "wrong"}}
    monkeypatch.setattr(study, "_load_bundle", lambda _: {"selection": selection, **protocol})
    with pytest.raises(ValueError, match="Frozen model route"):
        study._frozen(tmp_path, "factor", protocol, {"chat_model": "expected"})
