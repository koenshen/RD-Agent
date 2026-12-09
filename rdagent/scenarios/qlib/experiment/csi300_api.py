"""Resolve the two independent OpenAI-compatible services used in the course study."""

import os
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit


def _setting(env: Mapping[str, str], primary: str, *aliases: str) -> str:
    for name in (primary, *aliases):
        value = env.get(name, "").strip()
        if value:
            return value
    raise ValueError(f"Missing API setting {primary}")


def _base(value: str, endpoint: str, variable: str) -> str:
    # A Markdown link's target is the endpoint; the visible text may just be a label.
    link = re.fullmatch(r"\[[^\]]*\]\((.+)\)", value)
    if link:
        value = link[1].strip()
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1]
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname or re.search(r"\s", value):
            raise ValueError
        # Validate any explicit port while keeping the original authority for the SDK.
        _ = parts.port
    except ValueError:
        raise ValueError(f"Invalid HTTP(S) endpoint in {variable}") from None
    path = parts.path.rstrip("/").removesuffix(endpoint).rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _public_base(base: str) -> str:
    parts = urlsplit(base)
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _model_id(value: str, variable: str) -> str:
    # Normalize legacy route-prefixed values without stripping namespaces such as BAAI/.
    while value.startswith(("openai/", "litellm_proxy/")):
        value = value.split("/", 1)[1]
    if not re.fullmatch(r"[\w][\w.:+/-]*", value) or value.endswith("/") or "//" in value:
        raise ValueError(f"Invalid model ID in {variable}")
    return value


@dataclass(frozen=True)
class CourseAPI:
    chat_model: str
    chat_base: str = field(repr=False)
    chat_key: str = field(repr=False)
    embedding_model: str
    embedding_base: str = field(repr=False)
    embedding_key: str = field(repr=False)

    def log_settings(self) -> dict[str, str]:
        return {
            "chat_model": self.chat_model,
            "chat_base": _public_base(self.chat_base),
            "embedding_model": self.embedding_model,
            "embedding_base": _public_base(self.embedding_base),
        }

    def apply(self, environ: MutableMapping[str, str] | None = None) -> None:
        env = os.environ if environ is None else environ
        env.setdefault("LITELLM_CHAT_INCLUDE_USAGE", "True")
        chat_route = f"openai/{self.chat_model}"
        embedding_route = f"litellm_proxy/{self.embedding_model}"
        env.update(
            OPENAI_BASE_URL=self.chat_base,
            OPENAI_API_BASE=self.chat_base,
            OPENAI_API_KEY=self.chat_key,
            LITELLM_PROXY_API_BASE=self.embedding_base,
            LITELLM_PROXY_API_KEY=self.embedding_key,
            BACKEND="rdagent.oai.backend.LiteLLMAPIBackend",
            CHAT_MODEL=chat_route,
            LITELLM_CHAT_MODEL=chat_route,
            EMBEDDING_MODEL=embedding_route,
            LITELLM_EMBEDDING_MODEL=embedding_route,
            CHAT_MODEL_MAP="{}",
            LITELLM_CHAT_MODEL_MAP="{}",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
        )


def resolve_api(environ: Mapping[str, str] | None = None) -> CourseAPI:
    """Read the six course settings; support explicit per-service legacy aliases."""
    env = os.environ if environ is None else environ
    chat_base = _setting(env, "LLM_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL", "CHAT_OPENAI_BASE_URL")
    embedding_base = _setting(env, "EMBEDDING_BASE_URL", "LITELLM_PROXY_API_BASE", "EMBEDDING_OPENAI_BASE_URL")
    return CourseAPI(
        chat_model=_model_id(_setting(env, "LLM_MODEL_NAME", "LITELLM_CHAT_MODEL", "CHAT_MODEL"), "LLM_MODEL_NAME"),
        chat_base=_base(chat_base, "/chat/completions", "LLM_BASE_URL"),
        chat_key=_setting(env, "LLM_API_KEY", "OPENAI_API_KEY", "CHAT_OPENAI_API_KEY"),
        embedding_model=_model_id(_setting(env, "EMBEDDING_MODEL", "LITELLM_EMBEDDING_MODEL"), "EMBEDDING_MODEL"),
        embedding_base=_base(embedding_base, "/embeddings", "EMBEDDING_BASE_URL"),
        embedding_key=_setting(env, "EMBEDDING_API_KEY", "LITELLM_PROXY_API_KEY", "EMBEDDING_OPENAI_API_KEY"),
    )
